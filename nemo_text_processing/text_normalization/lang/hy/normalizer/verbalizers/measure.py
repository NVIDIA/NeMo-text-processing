# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# Copyright 2015 and onwards Google, Inc.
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

from nemo_text_processing.text_normalization.base import Measure
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_CHAR,
    NEMO_NOT_QUOTE,
    TokenFst,
    delete_double_quote,
    delete_space,
    insert_space,
)


class MeasureFst(Measure):
    """
    Finite state transducer for verbalizing measure, e.g.
        measure { cardinal { integer: "վաթսուն" } units: "կիլոգրամ" } -> վաթսուն կիլոգրամ

    Args:
        decimal: DecimalFst
        cardinal: CardinalFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    def __init__(self, decimal: TokenFst, cardinal: TokenFst, deterministic: bool = True, weight: float = 0):
        super().__init__(name="measure", deterministic=deterministic, weight=weight)
        optional_sign = pynini.closure(pynini.cross("negative: \"true\"", "-"), 0, 1)
        unit = (
            pynutil.delete("units:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
            + pynini.closure(delete_space)
        )
        graph_decimal = (
            pynutil.delete("decimal {")
            + pynini.closure(delete_space)
            + optional_sign
            + pynini.closure(delete_space)
            + decimal.numbers
            + pynini.closure(delete_space)
            + pynutil.delete("}")
        )
        graph_cardinal_first = (
            pynutil.delete("cardinal {")
            + pynini.closure(delete_space)
            + optional_sign
            + pynini.closure(delete_space)
            + cardinal.numbers
            + pynini.closure(delete_space)
            + pynutil.delete("}")
        )
        graph_cardinal_two = (
            pynutil.delete("cardinal {")
            + pynutil.delete(" integer: \"")
            + pynini.closure(delete_space)
            + optional_sign
            + pynini.closure(delete_space)
            + pynini.closure(NEMO_CHAR - " ", 1)
            + delete_double_quote
            + pynini.closure(delete_space)
            + pynutil.delete("} ")
        )
        graph_first = (graph_cardinal_first | graph_decimal) + pynini.closure(delete_space) + insert_space + unit
        graph_second = graph_cardinal_two + pynini.closure(delete_space) + insert_space + unit
        graph = graph_first | graph_second
        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
