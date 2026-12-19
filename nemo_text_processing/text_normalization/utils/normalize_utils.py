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

import hashlib
import json
import os
import re
import string
import sys
import time
from collections import OrderedDict
from typing import Dict, List, Union
from unicodedata import category

import pynini
from hydra.utils import get_class
from omegaconf import DictConfig, ListConfig
from sacremoses import MosesDetokenizer

from nemo_text_processing import logger
from nemo_text_processing.text_normalization.base.graph_utils import NEMO_SIGMA, TokenFst


def _split(sentences: List[str], delimiter: str, max_len: int, min_len: int):
    """
    Splits sentences based by the specified delimiter. Will attempt to split and combine sentences to get target
        min/max length.

    Args:
        sentences: Sentences to split into segments.
        delimiter: symbol to split by
        max_len: the maximum number of symbols in the output sentences (the result will be the closest len match)
        min_len: the minimum number of the output sentences (the result will be the closest len match)
    """
    result = []
    for sent in sentences:
        if len(sent) < max_len:
            result.append(sent)
            continue

        split_sent = sent.split(delimiter)
        # keep the delimiter
        split_sent = [(s + delimiter).strip() for s in split_sent[:-1]] + [split_sent[-1]]

        if "," in delimiter:
            # split based on comma usually results in too short utterance, combine sentences
            # that result in a single word split. It's usually not recommended to do that for other delimiters.
            comb = []
            for s in split_sent:
                # if the previous sentence is too short, combine it with the current sentence
                if len(comb) > 0 and (len(comb[-1].split()) <= min_len or len(s.split()) <= min_len):
                    comb[-1] = comb[-1] + " " + s
                else:
                    comb.append(s)
            result.extend(comb)
        else:
            result.extend(split_sent)
    return result


def additional_split(sentences: List[str], split_on_symbols: str, max_len: int = 1000, min_len: int = 2) -> List[str]:
    """
    Splits sentences by split_on_symbols.

    Args:
        sentences: Sentences to split into segments.
        split_on_symbols: Symbols to split sentences if eos sentence split resulted in a long sequence.
            Use '|' as a separator between symbols, for example: ';|:| ', will attempt to split each sentence
            by semi-colon ";", colon ":", and space " ".
        max_len: the maximum number of symbols in the output sentences (the result will be the closest len match)
        min_len: the minimum number of the output sentences (the result will be the closest len match)
    """
    if len(split_on_symbols) == 0:
        return sentences

    split_on_symbols = split_on_symbols.split("|")

    another_sent_split = []
    for sent in sentences:
        split_sent = [sent]
        for delimiter in split_on_symbols:
            if len(delimiter) == 0:
                continue
            split_sent = _split(
                split_sent, delimiter + " " if delimiter != " " else delimiter, max_len=max_len, min_len=min_len
            )
        another_sent_split.extend(split_sent)

    sentences = [s.strip() for s in another_sent_split if s.strip()]
    return sentences


PRESERVE_ORDER_KEY = "preserve_order"


"""
To normalize a single entry:
    python cli.py <INPUT_TEXT>

To normalize a .json manifest, or a text file with one entry per line:

    python cli.py \
        input_file=<PATH TO INPUT .JSON MANIFEST> \
        output_file=<PATH TO OUTPUT .JSON MANIFEST> \
        n_jobs=-1 \
        batch_size=300 \
        manifest_text_field="text" \
        normalizer.taggers.whitelist.args.input_file=<PATH TO YOUR WHITELIST>

    The config is configs/text_normalization/en.yaml; choose another with --lang (e.g. ru, en_lm). Any
    key in it can be overridden as key=value. To print the composed config, run:
    >>> python cli.py --cfg job

To integrate Normalizer in your script:
    >>> from omegaconf import OmegaConf
    >>> from nemo_text_processing.text_normalization.normalize import Normalizer
    >>> normalizer_en = Normalizer(OmegaConf.load("configs/text_normalization/en.yaml"))
    >>> normalizer_en.normalize("<INPUT_TEXT>")
    # normalize list of entries
    >>> normalizer_en.normalize_list(["<INPUT_TEXT1>", "<INPUT_TEXT2>"])
    # normalize .json manifest entries
    >>> normalizer_en.normalize_manifest(manifest=<PATH TO INPUT .JSON MANIFEST>, n_jobs=-1, batch_size=300,
                                        output_filename=<PATH TO OUTPUT .JSON MANIFEST>, text_field="text",
                                        punct_pre_process=False, punct_post_process=False)
"""


class Decoder:
    """
    Stands in for the decoder when the graphs are not folded: their lattices already carry text, so a lattice is its
    own decoding. False, so write_cache can tell there is no merged-label table to store.
    """

    def __bool__(self) -> bool:
        return False

    def __call__(self, lattice: "pynini.FstLike") -> "pynini.FstLike":
        return lattice


class PunctProcessor:
    """
    The punctuation handling around normalization: pre_process spaces out the brackets the tagger expects apart, and
    __call__ reattaches the punctuation the verbalizer emitted as separate tokens, then matches it back to the text
    as written. Moses decides quote direction by heuristic and reverses it when the source had it the other way, so
    the match against the original is the only way those cases are recovered.

    Args:
        lang: language of the detokenizer's rules
    """

    def __init__(self, lang: str):
        self.lang = lang
        self.detokenizer = MosesDetokenizer(lang=lang)

    def pre_process(self, text: str) -> str:
        """
        Optional text preprocessing before normalization (part of TTS TN pipeline)

        Args:
            text: string that may include semiotic classes

        Returns: text with spaces around punctuation marks
        """
        space_both = '[]'
        for punct in space_both:
            text = text.replace(punct, ' ' + punct + ' ')

        # remove extra space
        text = re.sub(r' +', ' ', text)
        return text

    def __call__(self, text: str, original: str, unescape: bool = True, add_unicode_punct: bool = False) -> str:
        """
        Detokenizes text and matches its punctuation and spaces to original.
        Moses puts a space after punctuation marks and attaches an opening quote "'" to the word to the right, so
        "12 test' example" normalized and detokenized is "twelve test 'example" -- the quote read as an opening one,
        which does not match the input and causes issues in TTS voice generation. Matching it back against original
        gives "twelve test' example".

        Args:
            text: the verbalized text, its punctuation still separate tokens
            original: the text before normalization, whose punctuation and spacing the output is matched to
            unescape: passed to the detokenizer
            add_unicode_punct: handle unicode punctuation marks as well as string.punctuation (slower)
        """
        input, normalized_text = original, self.detokenizer.detokenize([text], unescape=unescape)
        # in the post-processing WFST graph "``" are repalced with '"" quotes (otherwise single quotes "`" won't be handled correctly)
        # this function fixes spaces around them based on input sequence, so here we're making the same double quote replacement
        # to make sure these new double quotes work with this function
        if "``" in input and "``" not in normalized_text:
            input = input.replace("``", '"')
        input = [x for x in input]
        normalized_text = [x for x in normalized_text]
        punct_marks = [x for x in string.punctuation if x in input]

        if add_unicode_punct:
            punct_unicode = [
                chr(i)
                for i in range(sys.maxunicode)
                if category(chr(i)).startswith("P") and chr(i) not in punct_marks and chr(i) in input
            ]
            punct_marks = punct_marks.extend(punct_unicode)

        for punct in punct_marks:
            try:
                equal = True
                if input.count(punct) != normalized_text.count(punct):
                    equal = False
                idx_in, idx_out = 0, 0
                while punct in input[idx_in:]:
                    idx_out = normalized_text.index(punct, idx_out)
                    idx_in = input.index(punct, idx_in)

                    def _is_valid(idx_out, idx_in, normalized_text, input):
                        """Check if previous or next word match (for cases when punctuation marks are part of
                        semiotic token, i.e. some punctuation can be missing in the normalized text)"""
                        return (idx_out > 0 and idx_in > 0 and normalized_text[idx_out - 1] == input[idx_in - 1]) or (
                            idx_out < len(normalized_text) - 1
                            and idx_in < len(input) - 1
                            and normalized_text[idx_out + 1] == input[idx_in + 1]
                        )

                    if not equal and not _is_valid(idx_out, idx_in, normalized_text, input):
                        idx_in += 1
                        continue
                    if idx_in > 0 and idx_out > 0:
                        if normalized_text[idx_out - 1] == " " and input[idx_in - 1] != " ":
                            normalized_text[idx_out - 1] = ""

                        elif normalized_text[idx_out - 1] != " " and input[idx_in - 1] == " ":
                            normalized_text[idx_out - 1] += " "

                    if idx_in < len(input) - 1 and idx_out < len(normalized_text) - 1:
                        if normalized_text[idx_out + 1] == " " and input[idx_in + 1] != " ":
                            normalized_text[idx_out + 1] = ""
                        elif normalized_text[idx_out + 1] != " " and input[idx_in + 1] == " ":
                            normalized_text[idx_out] = normalized_text[idx_out] + " "
                    idx_out += 1
                    idx_in += 1
            except:
                logger.info(f"Skipping post-processing of {''.join(normalized_text)} for '{punct}'")

        normalized_text = "".join(normalized_text)
        return re.sub(r' +', ' ', normalized_text)


def with_data_hash(config) -> str:
    """
    config as JSON, with a sha1 of the files a grammar built from it reads: every non-Python file under each lang
    package config names, and its input_file args. A cached grammar whose data changed then fails its config check.
    """
    config = json.dumps(config, sort_keys=True, default=str)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    paths = sorted(
        os.path.relpath(os.path.join(d, f), root)
        for lang in set(re.findall(r"\blang\.(\w+)\.", config))
        for d, _, files in os.walk(os.path.join(root, "lang", lang))
        for f in files
        if not f.endswith((".py", ".pyc"))
    )
    h = hashlib.sha1()
    for path in paths + sorted({os.path.abspath(f) for f in re.findall(r'"input_file": "([^"]+)"', config)}):
        with open(os.path.join(root, path), "rb") as f:
            h.update(path.encode() + b"\0" + f.read())
    return json.dumps({"config": config, "data": h.hexdigest()}, sort_keys=True)


def build_grammar(name: str, fst_dict: dict, grammars: dict, entry: dict = None):
    """
    The grammar of entry <name> of fst_dict: its graph class built with its args, or, for an entry with rules instead
    of graph, the (input, output, left, right[, mode]) rules compiled as cdrewrite(cross(input, output), left, right,
    mode=mode) and composed in order, mode "obl" unless given; each element is a string or a list of strings (unioned),
    with "" for no context. Either way the grammar is given the entry's weight, which a UnionFst applies. An entry's
    layout, if given, replaces the class's layout attribute (the field orders it declares).

    Built once into grammars and shared from there. An arg naming another entry gets that entry's grammar, shared. An
    arg that is itself an entry ({graph | rules, weight, args}) gets a new grammar built from it, not shared: entry is
    that inline entry, built fresh under name.
    """
    shared = entry is None
    if shared:
        if name in grammars:
            return grammars[name]
        entry = fst_dict[name]
    start_time = time.time()
    if entry.get("rules") is not None:
        token = TokenFst(name=name, weight=entry.get("weight", 0.0), fields=set())
        graph = pynini.cdrewrite("", "", "", NEMO_SIGMA)
        for rule in entry["rules"]:
            tau_in, tau_out, left, right, *mode = [
                pynini.union(*x) if isinstance(x, (list, ListConfig)) else x for x in rule
            ]
            graph = (
                graph
                @ pynini.cdrewrite(
                    pynini.cross(tau_in, tau_out), left, right, NEMO_SIGMA, mode=mode[0] if mode else "obl"
                )
            ).optimize()
        token.fst = graph
    else:
        cls = get_class(entry["graph"])
        kwargs = {
            arg: (
                build_grammar(arg, fst_dict, grammars, value)
                if isinstance(value, (dict, DictConfig)) and ("graph" in value or "rules" in value)
                else (
                    build_grammar(value, fst_dict, grammars) if isinstance(value, str) and value in fst_dict else value
                )
            )
            for arg, value in entry.get("args", {}).items()
        }
        token = cls(**kwargs, weight=entry.get("weight", 0.0))
    if entry.get("layout"):
        token.layout = entry["layout"]
    if shared:
        grammars[name] = token
    logger.debug(f"{name}: {time.time() - start_time: .2f}s -- {token.fst.num_states()} nodes")
    return token


def build_grammars(fst_dict: dict) -> dict:
    """Every entry of fst_dict as its built grammar, by name (build_grammar): what a UnionFst is built from."""
    grammars = {}
    [build_grammar(name, fst_dict, grammars) for name in fst_dict]
    return grammars


def restore(far_file: str, name: str, config: str):
    """
    The grammar stored under name in far_file, or None if there is no far_file, it does not exist, or its __config__
    for name is not config. The decoder its folded labels need is one per .far, not one per grammar: restore_decoder.
    """
    if not far_file or not os.path.exists(far_file):
        return None
    far = pynini.Far(far_file, mode="r")
    if not (far.find("__config__") and json.loads(far.get_fst().string()).get(name) == config):
        logger.info(f"{far_file} was built from a different config, rebuilding {name}.")
        return None
    fst = far[name]
    del far
    logger.info(f"{name} was restored from {far_file}.")
    return fst


def restore_decoder(far_file: str):
    """
    The decoder stored under decode in far_file, which a .far has exactly when its grammars were folded, or None if
    there is no far_file, it does not exist, or it holds no decode (it was written without compress, or by a version
    that stored one decode_<name> per grammar).
    """
    if not far_file or not os.path.exists(far_file):
        return None
    far = pynini.Far(far_file, mode="r")
    decoder = far.get_fst() if far.find("decode") and far.get_key() == "decode" else None
    del far
    return decoder


def write_far(far_file: str, entries: dict, configs: dict):
    """
    entries written to far_file in key order, with configs by grammar name under __config__ in the form restore
    reads back; a restored graph is written as read, so it keeps its arc order.
    """
    entries = dict(entries, __config__=pynini.accep(pynini.escape(json.dumps(configs, sort_keys=True))))
    os.makedirs(os.path.dirname(os.path.abspath(far_file)), exist_ok=True)
    with pynini.Far(far_file, "w") as out:
        for key in sorted(entries):
            out[key] = entries[key]
