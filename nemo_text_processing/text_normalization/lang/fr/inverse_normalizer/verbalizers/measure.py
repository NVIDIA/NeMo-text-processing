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

from nemo_text_processing.text_normalization.base import Measure
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_CHAR,
    TokenFst,
    delete_double_quote,
    delete_space,
    insert_space,
)


class MeasureFst(Measure):
    """
    Finite state transducer for verbalizing measure, e.g.
        measure { negative: "true" cardinal { integer: "12" } units: "kg" } -> -12 kg

    Args:
        decimal: DecimalFst
        cardinal: CardinalFst
        fraction: FractionFst
        weight: the grammar's weight in a UnionFst's union
    """

    def __init__(self, decimal: TokenFst, cardinal: TokenFst, fraction: TokenFst, weight: float = 0):
        super().__init__(name="measure", weight=weight)
        optional_sign = pynini.closure(pynini.cross("negative: \"true\"", "-"), 0, 1)
        unit = (
            pynutil.delete("units:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_CHAR - " ", 1)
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
        graph_cardinal = (
            pynutil.delete("cardinal {")
            + pynini.closure(delete_space)
            + optional_sign
            + pynini.closure(delete_space)
            + cardinal.numbers @ decimal.group_by_threes  # measurements most obey three by three spacing
            + pynini.closure(delete_space)
            + pynutil.delete("}")
        )
        graph_fraction = (
            pynutil.delete("fraction {")
            + pynini.closure(delete_space)
            + optional_sign
            + pynini.closure(delete_space)
            + fraction.numbers
            + pynini.closure(delete_space)
            + pynutil.delete("}")
        )

        graph = (graph_cardinal | graph_decimal | graph_fraction) + pynini.closure(delete_space) + insert_space + unit
        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
