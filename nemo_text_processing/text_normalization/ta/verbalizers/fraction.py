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

import pynini
from pynini.lib import pynutil

from nemo_text_processing.text_normalization.ta.graph_utils import (
    AND_WORD,
    BY_WORD,
    MINUS_WORD,
    NEMO_NOT_QUOTE,
    GraphFst,
    delete_space,
    insert_space,
)


class FractionFst(GraphFst):
    """
    Finite state transducer for verbalizing fractions. The denominator is spoken first.
        fraction { numerator: "ஐந்து" denominator: "ஆறில்" } -> ஆறில் ஐந்து
        fraction { numerator: "மூன்று" zero_denominator: "சுழியம்" } -> மூன்று பை சுழியம்
        fraction { special: "முக்கால்" } -> முக்கால்
        fraction { integer_part: "ஆயிரம்" special: "அரை" } -> ஆயிரம் மற்றும் அரை
        fraction { negative: "true" integer_part: "இரண்டு" numerator: "மூன்று" denominator: "ஐந்தில்" }
            -> கழித்தல் இரண்டு மற்றும் ஐந்தில் மூன்று

    Args:
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, deterministic: bool = True):
        super().__init__(name="fraction", kind="verbalize", deterministic=deterministic)

        not_quotes = pynini.closure(NEMO_NOT_QUOTE, 1)
        close_quote = pynutil.delete('"')

        sign = pynini.closure(pynini.cross('negative: "true" ', MINUS_WORD) + insert_space, 0, 1)

        integer_part = pynutil.delete('integer_part: "') + not_quotes + close_quote
        numerator = pynutil.delete('numerator: "') + not_quotes + close_quote
        denominator = pynutil.delete('denominator: "') + not_quotes + close_quote
        zero_denominator = pynutil.delete('zero_denominator: "') + not_quotes + close_quote
        special = pynutil.delete('special: "') + not_quotes + close_quote

        integer = pynini.closure(integer_part + delete_space + pynutil.insert(f" {AND_WORD} "), 0, 1)

        regular = denominator + delete_space + insert_space + numerator
        by_zero = numerator + delete_space + pynutil.insert(f" {BY_WORD} ") + zero_denominator

        graph = sign + integer + (regular | by_zero | special)
        self.fst = self.delete_tokens(graph).optimize()
