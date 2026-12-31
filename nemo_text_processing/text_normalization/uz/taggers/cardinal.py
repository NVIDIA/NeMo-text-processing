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

import pynini
from pynini.lib import pynutil

from nemo_text_processing.text_normalization.en.graph_utils import (
    NEMO_DIGIT,
    NEMO_NOT_SPACE,
    GraphFst,
    insert_space,
)
from nemo_text_processing.text_normalization.uz.utils import get_abs_path


class CardinalFst(GraphFst):
    """
    Finite state transducer for classifying cardinals, e.g.
        1990 -> cardinal { integer: "bir ming toʻqqiz yuz toʻqson" }
        1 500 000 -> cardinal { integer: "bir million besh yuz ming" }

    "1000" on its own is read "ming", but "bir ming" is used when more digits follow (1001 -> "bir ming bir").
    Numbers up to 999 999 999 999 are supported, written without separators or with a space between
    groups of three digits.

    Args:
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, deterministic: bool = True):
        super().__init__(name="cardinal", kind="classify", deterministic=deterministic)

        digit = pynini.string_file(get_abs_path("data/numbers/digit.tsv")).invert()
        ties = pynini.string_file(get_abs_path("data/numbers/ties.tsv")).invert()
        digit_no_one = (NEMO_DIGIT - "1") @ digit

        # a block of exactly three digits, e.g. "105" -> "yuz besh"; "000" maps to an empty string
        hundreds = pynutil.delete("0") | pynini.cross("1", "yuz") | (digit_no_one + pynutil.insert(" yuz"))
        tens = pynutil.delete("0") | ties
        units = pynutil.delete("0") | digit
        block = hundreds + insert_space + tens + insert_space + units

        # squeeze the spaces left by deleted zeros; only non-empty results are accepted
        word = pynini.closure(NEMO_NOT_SPACE, 1)
        squeeze = (
            pynini.closure(pynutil.delete(" "))
            + word
            + pynini.closure(pynini.cross(pynini.closure(" ", 1), " ") + word)
            + pynini.closure(pynutil.delete(" "))
        )
        block_nonzero = (block @ squeeze).optimize()

        def scale(word: str):
            # a three-digit block followed by its scale word, dropped entirely when the block is "000"
            return (block_nonzero + pynutil.insert(f" {word} ")) | pynutil.delete("000")

        # pad the leading block to three digits; it may not start with zero
        lead = (
            (pynutil.insert("00") + (NEMO_DIGIT - "0"))
            | (pynutil.insert("0") + (NEMO_DIGIT - "0") + NEMO_DIGIT)
            | ((NEMO_DIGIT - "0") + NEMO_DIGIT ** 2)
        )
        group = NEMO_DIGIT ** 3

        up_to_hundreds = lead @ block_nonzero
        up_to_thousands = (lead @ scale("ming")) + (group @ (block_nonzero | pynutil.delete("000")))
        up_to_millions = (lead @ scale("million")) + (group @ scale("ming")) + (group @ (block_nonzero | pynutil.delete("000")))
        up_to_billions = (
            (lead @ scale("milliard"))
            + (group @ scale("million"))
            + (group @ scale("ming"))
            + (group @ (block_nonzero | pynutil.delete("000")))
        )
        graph = (up_to_hundreds | up_to_thousands | up_to_millions | up_to_billions) @ squeeze

        # "1000" alone is "ming"; every other number keeps "bir ming"
        graph = (pynini.difference(pynini.closure(NEMO_DIGIT, 1), "1000") @ graph) | pynini.cross("1000", "ming")
        graph = pynini.cross("0", "nol") | graph

        # optional space between groups of three digits, e.g. "1 500 000"
        separated = (
            (NEMO_DIGIT - "0")
            + pynini.closure(NEMO_DIGIT, 0, 2)
            + pynini.closure(pynutil.delete(pynini.union(" ", " ")) + NEMO_DIGIT ** 3, 1)
        )
        graph = graph | (separated @ graph)

        self.graph = graph.optimize()

        final_graph = pynutil.insert("integer: \"") + self.graph + pynutil.insert("\"")
        final_graph = self.add_tokens(final_graph)
        self.fst = final_graph.optimize()
