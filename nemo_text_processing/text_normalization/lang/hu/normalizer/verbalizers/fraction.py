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

from nemo_text_processing.text_normalization.base import Fraction
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_NOT_QUOTE,
    TokenFst,
    delete_double_quote,
    delete_field,
    insert_space,
)


class FractionFst(Fraction):
    """
    Finite state transducer for verbalizing fraction
        e.g. tokens { fraction { integer: "huszonhárom" numerator: "négy" denominator: "hatod" } } ->
        huszonhárom négy hatod

    Args:
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        lm: whether to use for hybrid LM
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["integer_part", "numerator", "denominator"],
        ["integer_part", "numerator", "denominator", "preserve_order"],
        ["negative", "integer_part", "numerator", "denominator"],
        ["negative", "integer_part", "numerator", "denominator", "preserve_order"],
        ["numerator", "denominator"],
        ["numerator", "denominator", "preserve_order"],
    ]

    def __init__(self, deterministic: bool = True, lm: bool = False, weight: float = 0):
        super().__init__(name="fraction", deterministic=deterministic, weight=weight)

        optional_sign = pynini.closure(pynini.cross("negative: \"true\"", "mínusz "), 0, 1)

        integer = pynutil.delete("integer_part: \"") + pynini.closure(NEMO_NOT_QUOTE) + pynutil.delete("\" ")

        numerator = pynutil.delete("numerator: \"") + pynini.closure(NEMO_NOT_QUOTE) + pynutil.delete("\" ")

        denominator = pynutil.delete("denominator: \"") + pynini.closure(NEMO_NOT_QUOTE) + delete_double_quote

        graph = numerator + insert_space + denominator
        if not deterministic:
            graph |= numerator + denominator

        conjunction = pynutil.insert("és ")
        if not deterministic and not lm:
            conjunction = pynini.closure(conjunction, 0, 1)

        integer = pynini.closure(optional_sign + integer + insert_space + conjunction, 0, 1)

        graph = delete_field(integer + graph, "preserve_order")

        self.graph = graph
        delete_tokens = self.delete_tokens(self.graph)
        self.fst = delete_tokens.optimize()
