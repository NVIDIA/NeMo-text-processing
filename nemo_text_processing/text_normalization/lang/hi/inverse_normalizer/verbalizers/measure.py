# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# Copyright 2024 and onwards Google, Inc.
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

from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_CHAR,
    TokenFst,
    delete_double_quote,
    delete_space,
    insert_space,
)
from nemo_text_processing.text_normalization.base import Measure


class MeasureFst(Measure):
    """
    Finite state transducer for verbalizing measure, e.g.
        measure { negative: "true" cardinal { integer: "१२" } units: "kg" } -> -१२ kg
        measure { decimal { negative: "true"  integer_part: "१२"  fractional_part: "५०"} units: "kg" } -> -१२.५० kg
        measure { units: "address" cardinal { integer: "७०० ओक स्ट्रीट" } preserve_order: true } -> ७०० ओक स्ट्रीट

    Args:
        decimal: DecimalFst
        cardinal: CardinalFst
        weight: the grammar's weight in a UnionFst's union
    """

    def __init__(self, cardinal: TokenFst, decimal: TokenFst, weight: float = 0):
        super().__init__(name="measure", weight=weight)
        optional_sign = pynini.closure(pynini.cross("negative: \"true\"", "-"), 0, 1)

        # Exclude "address" from regular unit matching so address path handles it
        unit = (
            pynutil.delete("units:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.difference(pynini.closure(NEMO_CHAR - " ", 1), pynini.accep("address"))
            + delete_double_quote
            + pynini.closure(delete_space)
        )
        graph_cardinal = (
            pynutil.delete("cardinal {")
            + pynini.closure(delete_space)
            + optional_sign
            + pynini.closure(delete_space)
            + cardinal.numbers
            + pynini.closure(delete_space)
            + pynutil.delete("}")
        )
        graph_decimal = (
            pynutil.delete("decimal {")
            + pynini.closure(delete_space)
            + decimal.numbers
            + pynini.closure(delete_space)
            + pynutil.delete("}")
        )
        graph_exception_bai = (
            pynutil.delete("cardinal {")
            + pynini.closure(delete_space)
            + optional_sign
            + pynini.closure(delete_space)
            + cardinal.numbers
            + pynini.closure(delete_space)
            + pynutil.delete("}")
        )
        graph = (graph_cardinal | graph_decimal) + pynini.closure(delete_space) + insert_space + unit
        graph |= graph_exception_bai + pynini.closure(pynini.closure(delete_space) + insert_space + unit)

        # Address verbalizer: units: "address" cardinal { integer: "..." } preserve_order: true
        preserve_order = (
            pynutil.delete("preserve_order:")
            + pynini.closure(delete_space)
            + pynutil.delete("true")
            + pynini.closure(delete_space)
        )
        address_graph = (
            pynutil.delete("units:")
            + pynini.closure(delete_space)
            + pynutil.delete("\"address\"")
            + pynini.closure(delete_space)
            + graph_cardinal
            + pynini.closure(delete_space)
            + pynini.closure(preserve_order)
        )
        graph |= address_graph

        delete_tokens = self.delete_tokens(graph)
        self.decimal = graph_decimal
        self.fst = delete_tokens.optimize()
