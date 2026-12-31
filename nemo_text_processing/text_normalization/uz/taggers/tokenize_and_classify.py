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

import pynini
from pynini.lib import pynutil

from nemo_text_processing.text_normalization.en.graph_utils import (
    INPUT_LOWER_CASED,
    NEMO_ALPHA,
    NEMO_NOT_SPACE,
    GraphFst,
    delete_extra_space,
    delete_space,
    generator_main,
)
from nemo_text_processing.text_normalization.uz.taggers.cardinal import CardinalFst
from nemo_text_processing.text_normalization.uz.taggers.ordinal import OrdinalFst
from nemo_text_processing.text_normalization.uz.taggers.punctuation import PunctuationFst
from nemo_text_processing.text_normalization.uz.taggers.word import WordFst
from nemo_text_processing.utils.logging import logger


class ClassifyFst(GraphFst):
    """
    Final class that composes all other classification grammars. This class can process an entire sentence, that is lower cased.
    For deployment, this grammar will be compiled and exported to OpenFst Finite State Archive (FAR) File.
    More details to deployment at NeMo/tools/text_processing_deployment.

    Args:
        input_case: accepting either "lower_cased" or "cased" input.
        deterministic: if True will provide a single transduction option,
            for False multiple options (used for audio-based normalization)
        cache_dir: path to a dir with .far grammar file. Set to None to avoid using cache.
        overwrite_cache: set to True to overwrite .far files
        whitelist: path to a file with whitelist replacements
    """

    def __init__(
        self,
        input_case: str = INPUT_LOWER_CASED,
        deterministic: bool = True,
        cache_dir: str = None,
        overwrite_cache: bool = False,
        whitelist: str = None,
    ):
        super().__init__(name="tokenize_and_classify", kind="classify", deterministic=deterministic)

        far_file = None
        if cache_dir is not None and cache_dir != "None":
            os.makedirs(cache_dir, exist_ok=True)
            far_file = os.path.join(cache_dir, f"_uz_tn_{deterministic}_deterministic_{input_case}.far")
        if not overwrite_cache and far_file and os.path.exists(far_file):
            self.fst = pynini.Far(far_file, mode="r")["tokenize_and_classify"]
            logger.info(f"ClassifyFst.fst was restored from {far_file}.")
        else:
            logger.info(f"Creating ClassifyFst grammars.")

            cardinal = CardinalFst(deterministic=deterministic)
            ordinal = OrdinalFst(cardinal=cardinal, deterministic=deterministic)
            word_graph = WordFst().fst
            punctuation = PunctuationFst()

            classify = (
                pynutil.add_weight(cardinal.fst, 1.1)
                | pynutil.add_weight(ordinal.fst, 1.1)
                | pynutil.add_weight(word_graph, 100)
            )

            # "5-sinf" -> ordinal "5-" followed by the word "sinf", written without a space
            # (the apostrophe is kept inside words such as "o'quvchi")
            punct_chars = pynini.union(*[c for c in "!#$%&()*+,-./:;<=>?@^_`{|}~\"" if c != "'"])
            # the ordinal suffixes themselves ("5-chi") are handled by OrdinalFst, not as a following word
            word_after_hyphen = pynini.difference(
                NEMO_ALPHA + pynini.closure(NEMO_NOT_SPACE - punct_chars), pynini.union("chi", "inchi", "nchi")
            )
            following_word = pynutil.insert("name: \"") + word_after_hyphen + pynutil.insert("\"")
            ordinal_with_word = (
                pynutil.insert("tokens { ")
                + ordinal.hyphen_fst
                + pynutil.insert(" } tokens { ")
                + following_word
                + pynutil.insert(" }")
            )

            punct = (
                pynutil.insert("tokens { ") + pynutil.add_weight(punctuation.fst, weight=1.1) + pynutil.insert(" }")
            )
            token = (pynutil.insert("tokens { ") + classify + pynutil.insert(" }")) | pynutil.add_weight(
                ordinal_with_word, 1.1
            )
            token_plus_punct = (
                pynini.closure(punct + pynutil.insert(" ")) + token + pynini.closure(pynutil.insert(" ") + punct)
            )

            graph = token_plus_punct + pynini.closure(delete_extra_space + token_plus_punct)
            graph = delete_space + graph + delete_space

            self.fst = graph.optimize()

            if far_file:
                generator_main(far_file, {"tokenize_and_classify": self.fst})
