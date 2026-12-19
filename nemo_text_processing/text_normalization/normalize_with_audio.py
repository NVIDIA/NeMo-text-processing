# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

import os
from typing import List, Optional

import orjson
import pynini
from hydra.utils import get_class
from omegaconf import DictConfig, OmegaConf
from pynini.lib import rewrite

from nemo_text_processing import logger
from nemo_text_processing.text_normalization.base.graph_utils import (
    ClassifyFst,
    ClassifyWithAudioFst,
    PostProcessFst,
    VerbalizeFst,
)
from nemo_text_processing.text_normalization.normalize import Normalizer
from nemo_text_processing.text_normalization.utils.field_permute import PermutationGenerator
from nemo_text_processing.text_normalization.utils.field_permute import TokenParser
from nemo_text_processing.text_normalization.utils.normalize_utils import PunctProcessor
from nemo_text_processing.text_normalization.utils.normalize_with_audio_utils import calculate_cer, get_alignment


class NormalizerWithAudio(Normalizer):
    """
    Normalizer class that converts text from written to spoken form.
    Useful for TTS preprocessing.

    The audio-based tagger is built from config's audio.taggers and audio.verbalizers: by default a ClassifyFst (or the
    class audio.tagger names, a full Python import path)
    and a VerbalizeFst, each tagged text verbalized in every permutation of its tokens' fields (for grammars whose
    verbalizer options depend on field order); with audio.compose, a ClassifyWithAudioFst, each class composed
    with its verbalizer. If config has a normalizer section, the deterministic Normalizer is
    built from config; its output is added to the options and used for alignment with pred_text.
    Otherwise lang, the post-processor (final), the token parser and the Moses detokenizer are set up here. Either
    section may be the path of a TN config (relative to configs/text_normalization unless absolute), whose section
    of the same name is used with its ${...} resolved against config's top-level keys.

    Args:
        config: a TN config with audio and normalizer sections (configs/text_normalization/en_with_audio.yaml);
            lm wraps every class but word in < > for the LM rescorer
    """

    def __init__(self, config: DictConfig):
        cache_dir = config.cache_dir
        if "normalizer" in config:
            super().__init__(config)
        else:
            self.tagger, self.verbalizer = None, None
            self.post_processor = (
                PostProcessFst(
                    fst_dict={"final": config.final},
                    far_file=os.path.join(cache_dir, config.verbalizer_far) if cache_dir else None,
                    overwrite_cache=config.overwrite_cache,
                )
                if config.final
                else None
            )
            if self.post_processor is None and config.verbose:
                logger.warning("No post-processor found.")
            self.parser = TokenParser()
            self.moses_detokenizer = PunctProcessor(lang=config.lang)
        audio = config.audio
        if isinstance(audio, str):
            path = (
                audio
                if os.path.isabs(audio)
                else os.path.join(os.path.dirname(__file__), "..", "..", "configs", "text_normalization", audio)
            )
            loaded = OmegaConf.load(path)
            loaded.merge_with({k: config[k] for k in config if k not in ("normalizer", "audio", "final")})
            audio = OmegaConf.create(OmegaConf.to_container(loaded.audio, resolve=True))
        self.lm = config.get("lm", False)
        far_file = os.path.join(cache_dir, config.audio_tagger_far) if cache_dir else None
        if audio.get("compose", False):
            self.tagger_non_deterministic = ClassifyWithAudioFst(
                fst_dict=audio.taggers,
                verbalizers=audio.verbalizers,
                lm=self.lm,
                far_file=far_file,
                overwrite_cache=config.overwrite_cache,
            )
            self.verbalizer_non_deterministic = None
        else:
            self.tagger_non_deterministic = get_class(
                audio.get("tagger", {}).get("graph", "nemo_text_processing.text_normalization.base.graph_utils.ClassifyFst")
            )(
                fst_dict=audio.taggers, far_file=far_file, overwrite_cache=config.overwrite_cache
            )
            self.verbalizer_non_deterministic = VerbalizeFst(
                fst_dict=audio.verbalizers,
                far_file=os.path.join(cache_dir, config.audio_verbalizer_far) if cache_dir else None,
                overwrite_cache=config.overwrite_cache,
            )

    def normalize(
        self,
        text: str,
        n_tagged: int,
        punct_post_process: bool = True,
        verbose: bool = False,
        pred_text: Optional[str] = None,
        cer_threshold: float = -1,
        **kwargs,
    ) -> str:
        """
        Main function. Normalizes tokens from written to spoken form
            e.g. 12 kg -> twelve kilograms

        Args:
            text: string that may include semiotic classes
            n_tagged: number of tagged options to consider, -1 - to get all possible tagged options
            punct_post_process: whether to normalize punctuation
            verbose: whether to print intermediate meta information
            pred_text: ASR model transcript
            cer_threshold: if CER for pred_text and the normalization option is above the cer_threshold,
                default deterministic normalization will be used. Set to -1 to disable cer-based filtering.
                Specify the value in %, e.g. 100 not 1.
            **kwargs: ignored

        Returns:
            normalized text options (usually there are multiple ways of normalizing a given semiotic class)
        """
        if not pred_text or self.tagger is None:
            return self.normalize_non_deterministic(
                text=text, n_tagged=n_tagged, punct_post_process=punct_post_process, verbose=verbose
            )

        try:
            det_norm = super().normalize(
                text=text, punct_pre_process=False, punct_post_process=punct_post_process
            )
        except RecursionError:
            raise RecursionError("RecursionError. Try decreasing --max_number_of_permutations_per_split")

        semiotic_spans, pred_text_spans, norm_spans, text_with_span_tags_list, masked_idx_list = get_alignment(
            text, det_norm, pred_text, verbose=False
        )

        for sem_tag_idx, (cur_semiotic_span, cur_pred_text, cur_deter_norm) in enumerate(
            zip(semiotic_spans, pred_text_spans, norm_spans)
        ):
            if len(cur_semiotic_span) == 0:
                text_with_span_tags_list[masked_idx_list[sem_tag_idx]] = ""
            else:
                non_deter_options = self.normalize_non_deterministic(
                    text=cur_semiotic_span,
                    n_tagged=n_tagged,
                    punct_post_process=punct_post_process,
                    verbose=verbose,
                )
                try:
                    best_option, cer, _ = self.select_best_match(
                        normalized_texts=non_deter_options,
                        pred_text=cur_pred_text,
                        verbose=verbose,
                    )
                    if cer_threshold > 0 and cer > cer_threshold:
                        best_option = cur_deter_norm
                        if verbose:
                            logger.info(
                                f"CER of the best normalization option is above cer_theshold, using determinictis option. CER: {cer}"
                            )
                except:
                    # fall back to the default normalization option
                    best_option = cur_deter_norm

                text_with_span_tags_list[masked_idx_list[sem_tag_idx]] = best_option

        return " ".join(text_with_span_tags_list).replace("  ", " ")

    def normalize_non_deterministic(
        self, text: str, n_tagged: int, punct_post_process: bool = True, verbose: bool = False
    ):
        # get deterministic option
        if self.tagger:
            deterministic_form = super().normalize(
                text=text, punct_pre_process=False, punct_post_process=punct_post_process
            )
        else:
            deterministic_form = None

        original_text = text

        text = self.moses_detokenizer.pre_process(text)  # to handle []
        text = text.strip()
        if not text:
            if verbose:
                logger.info(text)
            return text

        text = pynini.escape(text)
        if self.lm and self.moses_detokenizer.lang not in ["en"]:
            raise ValueError(f"{self.moses_detokenizer.lang} is not supported in LM mode")
        tagged_texts, weights = self._get_tagged_text(text, n_tagged)
        if self.verbalizer_non_deterministic is None:
            lattices = [self(self.post_processor, text.strip()) if text.strip() else None for text in tagged_texts]
            normalized_texts = [
                "" if l is None else (self.decoder(l) if self.decoder else l).string() for l in lattices
            ]
        else:
            normalized_texts = []
            for tagged_text in tagged_texts:
                self._verbalize(tagged_text, normalized_texts, n_tagged, verbose=verbose)

        if not normalized_texts:
            logger.warning("Failed text: " + text + ", normalized_texts: " + str(normalized_texts))
            return text

        if punct_post_process:
            # do post-processing based on Moses detokenizer
            if self.moses_detokenizer:
                normalized_texts = [
                    self.moses_detokenizer(t, original_text)
                    for t in normalized_texts
                ]

        if self.lm:
            remove_dup = sorted(set(zip(normalized_texts, weights)), key=lambda x: x[1])
            normalized_texts, weights = zip(*remove_dup)
            return list(normalized_texts), weights

        if deterministic_form is not None:
            normalized_texts.append(deterministic_form)

        normalized_texts = set(normalized_texts)
        return normalized_texts

    def normalize_line(
        self,
        n_tagged: int,
        line: str,
        verbose: bool = False,
        punct_pre_process=False,
        punct_post_process=True,
        text_field: str = "text",
        asr_pred_field: str = "pred_text",
        output_field: str = "normalized",
        cer_threshold: float = -1,
    ):
        """
        Normalizes "text_field" in line from a .json manifest

        Args:
            n_tagged: number of normalization options to return
            line: line of a .json manifest
            verbose: set to True to see intermediate output of normalization
            punct_pre_process: set to True to do punctuation pre-processing
            punct_post_process: set to True to do punctuation post-processing
            text_field: name of the field in the manifest to normalize
            asr_pred_field: name of the field in the manifest with ASR predictions
            output_field: name of the field in the manifest to save normalized text
            cer_threshold: if CER for pred_text and the normalization option is above the cer_threshold,
                default deterministic normalization will be used. Set to -1 to disable cer-based filtering.
                Specify the value in %, e.g. 100 not 1.
        """
        line = orjson.loads(line)

        normalized_text = self.normalize(
            text=line[text_field],
            verbose=verbose,
            n_tagged=n_tagged,
            punct_post_process=punct_post_process,
            pred_text=line[asr_pred_field],
            cer_threshold=cer_threshold,
        )
        line[output_field] = normalized_text
        return line

    def _get_tagged_text(self, text, n_tagged):
        """
        Returns the outputs of the non-deterministic tagger for text and their weights, lightest first.
        For en, the tagger's fst_no_digits is tried first, unless text has [ ] (to keep arpabet phonemes).
        Args;
            text: input  text
            n_tagged: number of tagged options to consider, -1 - return all possible tagged options
        """
        tagger = self.tagger_non_deterministic
        lattice = None
        if self.moses_detokenizer.lang == "en" and not ("[" in text and "]" in text):
            try:
                lattice = rewrite.rewrite_lattice(text, tagger.fst_no_digits)
            except pynini.lib.rewrite.Error:
                pass
        if lattice is None:
            lattice = rewrite.rewrite_lattice(text, tagger.fst)
        if n_tagged != -1:
            lattice = rewrite.lattice_to_nshortest(lattice, n_tagged)
        tagged = sorted(((x[1], float(x[2])) for x in lattice.paths().items()), key=lambda x: x[1])
        return [t for t, _ in tagged], [w for _, w in tagged]

    def _verbalize(self, tagged_text: str, normalized_texts: List[str], n_tagged: int, verbose: bool = False):
        """
        Verbalizes tagged text in every permutation of its tokens' fields, adding the options to normalized_texts

        Args:
            tagged_text: text with tags
            normalized_texts: list of possible normalization options
            n_tagged: number of verbalized options to keep per permutation
            verbose: if true prints intermediate classification results
        """
        self.parser(tagged_text)
        tokens = self.parser.parse()
        for tagged_text_reordered in PermutationGenerator().generate_permutations(tokens):
            try:
                tagged_text_reordered = pynini.escape(tagged_text_reordered)
                normalized_texts.extend(
                    rewrite.top_rewrites(tagged_text_reordered, self.verbalizer_non_deterministic.fst, n_tagged)
                )
                if verbose:
                    logger.info(tagged_text_reordered)
            except pynini.lib.rewrite.Error:
                continue

    def select_best_match(
        self,
        normalized_texts: List[str],
        pred_text: str,
        verbose: bool = False,
        remove_punct: bool = False,
    ):
        """
        Selects the best normalization option based on the lowest CER

        Args:
            normalized_texts: normalized text options
            pred_text: ASR model transcript of the audio file corresponding to the normalized text
            verbose: whether to print intermediate meta information
            remove_punct: whether to remove punctuation before calculating CER

        Returns:
            normalized text with the lowest CER and CER value
        """
        normalized_text, cer, idx = min(calculate_cer(normalized_texts, pred_text, remove_punct), key=lambda x: x[1])

        if verbose:
            logger.info('-' * 30)
            for option in normalized_texts:
                logger.info(option)
            logger.info('-' * 30)
        return normalized_text, cer, idx
