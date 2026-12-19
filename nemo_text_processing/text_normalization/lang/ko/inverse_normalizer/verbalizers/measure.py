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

from nemo_text_processing.text_normalization.base import Measure
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_NOT_QUOTE,
    TokenFst,
    delete_double_quote,
    delete_space,
    insert_hyphen,
    insert_space,
)


class MeasureFst(Measure):
    """
    Finite state transducer for classifying measure
        e.g. 십이 킬로그램 -> measure { cardinal { integer: "12" } units: "kg" }

    Args:
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [["cardinal", "units"], ["decimal", "units"], ["fraction", "units"]]

    def __init__(self, weight: float = 0):
        super().__init__(name="measure", weight=weight)

        measurement = pynini.closure(NEMO_NOT_QUOTE, 1)

        optional_sign = pynini.closure(
            pynutil.delete('negative: "true"') + pynini.closure(delete_space) + insert_hyphen, 0, 1
        )

        unit = pynutil.delete('units: "') + measurement + delete_double_quote

        graph_cardinal = (
            pynutil.delete("cardinal {")
            + pynini.closure(delete_space)
            + optional_sign
            + pynini.closure(delete_space)
            + pynutil.delete('integer: "')
            + measurement
            + delete_double_quote
            + pynini.closure(delete_space)
            + pynutil.delete("}")
        )

        graph_decimal = (
            pynutil.delete("decimal {")
            + pynini.closure(delete_space)
            + optional_sign
            + pynini.closure(delete_space)
            + pynutil.delete('integer_part: "')
            + measurement
            + delete_double_quote
            + pynini.closure(delete_space)
            + pynutil.delete('fractional_part: "')
            + pynutil.insert(".")
            + measurement
            + delete_double_quote
            + pynini.closure(delete_space)
            + pynutil.delete("}")
        )

        graph_fraction = (
            pynutil.delete("fraction {")
            + pynini.closure(delete_space)
            + optional_sign
            + pynini.closure(delete_space)
            + pynutil.delete('numerator: "')
            + measurement
            + delete_double_quote
            + pynini.closure(delete_space)
            + pynutil.delete('denominator: "')
            + pynutil.insert("/")
            + measurement
            + delete_double_quote
            + pynini.closure(delete_space)
            + pynutil.delete("}")
        )

        graph = (graph_cardinal | graph_decimal | graph_fraction) + pynini.closure(delete_space) + insert_space + unit

        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
