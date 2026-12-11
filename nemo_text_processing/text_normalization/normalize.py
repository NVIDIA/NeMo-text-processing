# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib
import itertools
import os
import re
import sys
from collections import OrderedDict
from math import factorial, prod
from pathlib import Path
from typing import Dict, List, Optional, Union

import orjson
import pynini
import regex
from joblib import Parallel, delayed
from omegaconf import DictConfig, OmegaConf
from pynini.lib.rewrite import top_rewrite
from sacremoses import MosesDetokenizer
from tqdm import tqdm

from nemo_text_processing import logger
from nemo_text_processing.text_normalization.base.graph_utils import ClassifyFst, PostProcessFst, VerbalizeFst
from nemo_text_processing.text_normalization.utils.data_loader_utils import post_process_punct, pre_process
from nemo_text_processing.text_normalization.utils.normalize_utils import (
    PRESERVE_ORDER_KEY,
    TokenParser,
    additional_split,
)

# this is to handle long input
sys.setrecursionlimit(3000)

SPACE_DUP = re.compile(' {2,}')


class Normalizer:
    """
    Normalizer class that converts text from written to spoken form.
    Useful for TTS preprocessing.

    The tagger, verbalizer and post-processor are built from config's normalizer.taggers, normalizer.verbalizers and
    final; the tagger is base ClassifyFst unless normalizer.tagger names another class (a full Python import
    path), and the verbalizer likewise base VerbalizeFst unless normalizer.verbalizer names another. normalizer may
    instead be the path of a TN config (relative to configs/text_normalization unless absolute), whose normalizer section is used with its ${...} resolved against that config's own keys. It also reads from config:
        lang: language of the Moses detokenizer and of sentence splitting
        cache_dir: path to a dir with .far grammar files. None to avoid using cache.
        tagger_far, verbalizer_far, final_far: names of the tagger, verbalizer and post-processor .far files in cache_dir
        overwrite_cache: set to True to overwrite .far files
        post_process: WFST-based post processing, e.g. to remove extra spaces added during TN.
            Note: punct_post_process flag in normalize() supports all languages.
        max_number_of_permutations_per_split: a maximum number
            of permutations which can be generated from input sequence of tokens.
        verbose: whether to warn when there is no post-processor

    Args:
        config: a TN config (configs/text_normalization/<lang>.yaml)
        deterministic: overrides config.deterministic if given
        lm: overrides config.lm if given
    """

    def __init__(
        self,
        config: DictConfig,
        deterministic: bool = None,
        lm: bool = None,
    ):
        if deterministic is not None:
            config.deterministic = deterministic
        if lm is not None:
            config.lm = lm
        if isinstance(config.normalizer, str):
            path = (
                config.normalizer
                if os.path.isabs(config.normalizer)
                else os.path.join(
                    os.path.dirname(__file__), "..", "..", "configs", "text_normalization", config.normalizer
                )
            )
            loaded = OmegaConf.load(path)
            loaded.merge_with({k: config[k] for k in config if k not in ("normalizer", "audio", "final")})
            config.normalizer = OmegaConf.to_container(loaded.normalizer, resolve=True)
        cache_dir = config.cache_dir
        self.lang = config.lang
        package, cls = config.normalizer.get(
            "tagger", "nemo_text_processing.text_normalization.base.graph_utils.ClassifyFst"
        ).rsplit(".", 1)
        self.tagger = getattr(importlib.import_module(package), cls)(
            fst_dict=config.normalizer.taggers,
            far_file=os.path.join(cache_dir, config.tagger_far) if cache_dir else None,
            overwrite_cache=config.overwrite_cache,
        )
        package, cls = config.normalizer.get(
            "verbalizer", "nemo_text_processing.text_normalization.base.graph_utils.VerbalizeFst"
        ).rsplit(".", 1)
        self.verbalizer = getattr(importlib.import_module(package), cls)(
            fst_dict=config.normalizer.verbalizers,
            far_file=os.path.join(cache_dir, config.verbalizer_far) if cache_dir else None,
            overwrite_cache=config.overwrite_cache,
        )
        self.post_processor = (
            PostProcessFst(
                fst_dict={"final": config.final},
                far_file=os.path.join(cache_dir, config.final_far) if cache_dir else None,
                overwrite_cache=config.overwrite_cache,
            )
            if config.post_process and config.final
            else None
        )
        if self.post_processor is None and config.post_process and config.verbose:
            logger.warning("No post-processor found.")

        self.max_number_of_permutations_per_split = config.max_number_of_permutations_per_split
        self.parser = TokenParser()
        self.moses_detokenizer = MosesDetokenizer(lang=self.lang)

    def normalize_list(
        self,
        texts: List[str],
        verbose: bool = False,
        punct_pre_process: bool = False,
        punct_post_process: bool = False,
        batch_size: int = 1,
        n_jobs: int = 1,
        **kwargs,
    ):
        """
        NeMo text normalizer

        Args:
            texts: list of input strings
            verbose: whether to print intermediate meta information
            punct_pre_process: whether to do punctuation pre-processing
            punct_post_process: whether to do punctuation post-processing
            n_jobs: the maximum number of concurrently running jobs. If -1 all CPUs are used. If 1 is given,
                no parallel computing code is used at all, which is useful for debugging. For n_jobs below -1,
                (n_cpus + 1 + n_jobs) are used. Thus for n_jobs = -2, all CPUs but one are used.
            batch_size: Number of examples for each process
            **kwargs: passed to normalize

        Returns converted list input strings
        """

        def _process_batch(batch):
            return [
                self.normalize(
                    text,
                    verbose=verbose,
                    punct_pre_process=punct_pre_process,
                    punct_post_process=punct_post_process,
                    **kwargs,
                )
                for text in tqdm(batch)
            ]

        batch = max(1, min(len(texts), batch_size))
        normalized_texts = Parallel(n_jobs=n_jobs)(
            delayed(_process_batch)(texts[i : i + batch]) for i in range(0, len(texts), batch)
        )
        return list(itertools.chain(*normalized_texts))

    def _estimate_number_of_permutations_in_nested_dict(
        self, token_group: Dict[str, Union[OrderedDict, str, bool]]
    ) -> int:
        return factorial(len(token_group)) * prod(
            self._estimate_number_of_permutations_in_nested_dict(v)
            for v in token_group.values()
            if isinstance(v, dict)
        )

    def _split_tokens_to_reduce_number_of_permutations(self, tokens: List[dict]) -> List[List[dict]]:
        """
        Splits a sequence of tokens in a smaller sequences of tokens in a way that maximum number of composite
        tokens permutations does not exceed ``max_number_of_permutations_per_split``.

        For example,

        .. code-block:: python

            # setup normalizer with self.max_number_of_permutations_per_split=6
             tokens = [
                {"tokens": {"date": {"year": "twenty eighteen", "month": "december", "day": "thirty one"}}},
                {"tokens": {"date": {"year": "twenty eighteen", "month": "january", "day": "eight"}}},
            ]
            split = normalizer._split_tokens_to_reduce_number_of_permutations(tokens)
            assert split == [
                [{"tokens": {"date": {"year": "twenty eighteen", "month": "december", "day": "thirty one"}}}],
                [{"tokens": {"date": {"year": "twenty eighteen", "month": "january", "day": "eight"}}}],
            ]

        Date tokens contain 3 items each which gives 6 permutations for every date. Since there are 2 dates, total
        number of permutations would be ``6 * 6 == 36``. Parameter ``self.max_number_of_permutations_per_split`` equals 6,
        so input sequence of tokens is split into 2 smaller sequences.

        Args:
            tokens: a list of dictionaries, possibly nested.

        Returns:
            a list of smaller sequences of tokens resulting from ``tokens`` split.
        """
        splits = []
        prev_end_of_split = 0
        current_number_of_permutations = 1
        for i, token_group in enumerate(tokens):
            n = self._estimate_number_of_permutations_in_nested_dict(token_group)
            if n * current_number_of_permutations > self.max_number_of_permutations_per_split:
                splits.append(tokens[prev_end_of_split:i])
                prev_end_of_split = i
                current_number_of_permutations = 1
            if n > self.max_number_of_permutations_per_split:
                raise ValueError(
                    f"Could not split token list with respect to condition that every split can generate number of "
                    f"permutations less or equal to "
                    f"`self.max_number_of_permutations_per_split={self.max_number_of_permutations_per_split}`. "
                    f"There is an unsplittable token group that generates more than "
                    f"{self.max_number_of_permutations_per_split} permutations. Try to increase "
                    f"`--max_number_of_permutations_per_split` parameter."
                )
            current_number_of_permutations *= n
        splits.append(tokens[prev_end_of_split:])
        return splits

    def normalize(
        self, text: str, verbose: bool = False, punct_pre_process: bool = False, punct_post_process: bool = False
    ) -> str:
        """
        Main function. Normalizes tokens from written to spoken form
            e.g. 12 kg -> twelve kilograms

        Args:
            text: string that may include semiotic classes
            punct_pre_process: whether to perform punctuation pre-processing, for example, [25] -> [ 25 ]
            punct_post_process: whether to normalize punctuation
            verbose: whether to print intermediate meta information

        Returns: spoken form
        """
        logger.setLevel('DEBUG' if verbose else 'INFO')
        if len(text.split()) > 500:
            logger.warning(
                "Your input is too long and could take a long time to normalize. "
                "Use split_text_into_sentences() to make the input shorter and then call normalize_list()."
            )
        original_text = text
        if punct_pre_process:
            text = pre_process(text)
        text = text.strip()
        if not text:
            return text
        text = pynini.escape(text)
        tagged_text = pynini.shortestpath(text @ self.tagger.fst, nshortest=1, unique=True).string()
        logger.debug(tagged_text)

        self.parser(tagged_text)
        output = ""
        for s in self._split_tokens_to_reduce_number_of_permutations(self.parser.parse()):
            try:
                for tagged_text in self.generate_permutations(s):
                    tagged_text = pynini.escape(tagged_text)
                    verbalizer_lattice = tagged_text @ self.verbalizer.fst
                    if verbalizer_lattice.num_states() != 0:
                        break
                output += ' ' + pynini.shortestpath(verbalizer_lattice, nshortest=1, unique=True).string()
            except Exception as e:
                logger.warning("Failed text: " + text + str(e))
                return text
        output = SPACE_DUP.sub(' ', output[1:])

        if self.post_processor is not None:
            output = self.post_process(output)

        if punct_post_process:
            output = self.moses_detokenizer.detokenize([output], unescape=False)
            output = post_process_punct(input=original_text, normalized_text=output)

        return output

    def normalize_line(
        self,
        line: str,
        verbose: bool = False,
        punct_pre_process=False,
        punct_post_process=True,
        text_field: str = "text",
        output_field: str = "normalized",
        **kwargs,
    ):
        """
        Normalizes "text_field" in line from a .json manifest

        Args:
            line: line of a .json manifest
            verbose: set to True to see intermediate output of normalization
            punct_pre_process: set to True to do punctuation pre-processing
            punct_post_process: set to True to do punctuation post-processing
            text_field: name of the field in the manifest to normalize
            output_field: name of the field in the manifest to save normalized text
            **kwargs: passed to normalize
        """
        line = orjson.loads(line)

        line[output_field] = self.normalize(
            text=line[text_field],
            verbose=verbose,
            punct_pre_process=punct_pre_process,
            punct_post_process=punct_post_process,
            **kwargs,
        )
        return line

    def normalize_manifest(
        self,
        manifest: str,
        n_jobs: int,
        punct_pre_process: bool,
        punct_post_process: bool,
        batch_size: int,
        output_filename: Optional[str] = None,
        text_field: str = "text",
        output_field: str = "normalized",
        verbose: bool = False,
        **kwargs,
    ):
        """
        Normalizes "text_field" from .json manifest.

        Args:
            manifest: path to .json manifest file
            n_jobs: the maximum number of concurrently running jobs. If -1 all CPUs are used. If 1 is given,
                no parallel computing code is used at all, which is useful for debugging. For n_jobs below -1,
                (n_cpus + 1 + n_jobs) are used. Thus for n_jobs = -2, all CPUs but one are used.
            punct_pre_process: set to True to do punctuation pre-processing
            punct_post_process: set to True to do punctuation post-processing
            batch_size: number of samples to process per iteration (int)
            output_filename: path to .json file to save normalized text
            text_field: name of the field in the manifest to normalize
            output_field: name of the field in the manifest to save normalized text
            verbose: set to True to see intermediate output of normalization
            **kwargs: extra args for audio-based normalization, passed to normalize
        """

        def _process_batch(batch):
            return [
                self.normalize_line(
                    line=line,
                    verbose=verbose,
                    punct_pre_process=punct_pre_process,
                    punct_post_process=punct_post_process,
                    text_field=text_field,
                    output_field=output_field,
                    **kwargs,
                )
                for line in tqdm(batch)
            ]

        if output_filename is None:
            output_filename = str(Path(manifest).with_name(f"{Path(manifest).stem}_normalized{Path(manifest).suffix}"))

        with open(manifest, 'r') as f:
            lines = f.readlines()

        logger.warning(f'Normalizing {len(lines)} line(s) of {manifest}...')

        batch = max(1, min(len(lines), batch_size))
        normalized_lines = Parallel(n_jobs=n_jobs)(
            delayed(_process_batch)(lines[i : i + batch]) for i in range(0, len(lines), batch)
        )

        with open(output_filename, "wb") as f_out:
            for line in itertools.chain(*normalized_lines):
                if isinstance(line[output_field], set):
                    if len(line[output_field]) > 1:
                        logger.warning("Len of " + str(line[output_field]) + " > 1 ")
                    line[output_field] = line[output_field].pop()
                f_out.write(orjson.dumps(line, option=orjson.OPT_APPEND_NEWLINE))

        logger.warning(f'Normalized version saved at {output_filename}')

    def split_text_into_sentences(self, text: str, additional_split_symbols: str = "") -> List[str]:
        r"""
        Split text into sentences.

        Args:
            text: text
            additional_split_symbols: Symbols to split sentences if eos sentence split resulted in a long sequence.
                Use '|' as a separator between symbols, for example: ';|:'. Use '\s' to split by space.

        Returns list of sentences
        """
        lower_case_unicode, upper_case_unicode = ("\u0430-\u04ff", "\u0410-\u042f") if self.lang == "ru" else ("", "")

        # end of quoted speech - to be able to split sentences by full stop
        text = re.sub(r"([\.\?\!])([\"\'])", r"\g<2>\g<1> ", text)

        # remove extra space
        text = re.sub(r" +", " ", text)

        # remove space in the middle of the lower case abbreviation to avoid splitting into separate sentences
        matches = re.findall(rf"[a-z{lower_case_unicode}]\.\s[a-z{lower_case_unicode}]\.", text)
        for match in matches:
            text = text.replace(match, match.replace(". ", "."))

        # Read and split transcript by utterance (roughly, sentences)
        split_pattern = rf"(?<!\w\.\w.)(?<![A-Z{upper_case_unicode}][a-z{lower_case_unicode}]+\.)(?<![A-Z{upper_case_unicode}]\.)(?<=\.|\?|\!|\.”|\?”\!”)\s(?![0-9]+[a-z]*\.)"
        sentences = regex.split(split_pattern, text)
        return additional_split(sentences, additional_split_symbols)

    def _permute(self, d: OrderedDict) -> List[str]:
        """
        Creates reorderings of dictionary elements and serializes as strings

        Args:
            d: (nested) dictionary of key value pairs

        Return permutations of different string serializations of key value pairs
        """
        l = []
        d_permutations = [d.items()] if PRESERVE_ORDER_KEY in d else itertools.permutations(d.items())
        for perm in d_permutations:
            subl = [""]
            for k, v in perm:
                if isinstance(v, str):
                    subl = [x + f"{k}: \"{v}\" " for x in subl]
                elif isinstance(v, OrderedDict):
                    subl = [x + f" {k} {{ " + r + " } " for x in subl for r in self._permute(v)]
                elif isinstance(v, bool):
                    subl = [x + f"{k}: true " for x in subl]
                else:
                    raise ValueError("Key: " + str(k) + " Value: " + str(v))
            l.extend(subl)
        return l

    def generate_permutations(self, tokens: List[dict]):
        """
        Generates permutations of string serializations of list of dictionaries

        Args:
            tokens: list of dictionaries

        Returns string serialization of list of dictionaries
        """
        return ("".join(p) for p in itertools.product(*map(self._permute, tokens)))

    def post_process(self, normalized_text: 'pynini.FstLike') -> str:
        """
        Runs post-processing graph on normalized text

        Args:
            normalized_text: normalized text

        Returns: shortest path
        """
        normalized_text = normalized_text.strip()
        if not normalized_text:
            return normalized_text
        if self.post_processor is not None:
            normalized_text = top_rewrite(pynini.escape(normalized_text), self.post_processor.fst)
        return normalized_text
