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

from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_CHAR,
    NEMO_NOT_QUOTE,
    NEMO_SIGMA,
    NEMO_SPACE,
    TokenFst,
    delete_double_quote,
    delete_space,
    insert_hyphen,
)
from nemo_text_processing.text_normalization.base import Measure


class MeasureFst(Measure):
    """
    Finite state transducer for verbalizing measure, in Hebrew.
    Some measures are concatenated to the numbers and other are don't (two measure lists)
        e.g. measure { cardinal { integer: "3" } units: "מ״ג" } -> 3 מ״ג
        e.g. measure { cardinal { integer: "1000" } units: "%" } -> 1,000%
        e.g. measure { units: "%" cardinal { integer: "1" } } -> 1%
        e.g. measure { units: "ס״מ" cardinal { integer: "1" } } -> 1 ס״מ
        e.g. measure { prefix: "ל" cardinal { integer: "4" } units: "ס״מ" } -> ל-4 ס״מ

    Args:
        decimal: DecimalFst
        cardinal: CardinalFst
        weight: the grammar's weight in a UnionFst's union
    """

    def __init__(self, decimal: TokenFst, cardinal: TokenFst, weight: float = 0):
        super().__init__(name="measure", weight=weight)

        optional_prefix = pynini.closure(
            pynutil.delete("morphosyntactic_features:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + insert_hyphen
            + delete_double_quote
            + pynini.closure(delete_space),
            0,
            1,
        )

        # Removes the negative attribute and leaves the sign if occurs
        optional_sign = pynini.closure(
            pynutil.delete("negative:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.accep("-")
            + delete_double_quote
            + pynini.closure(delete_space),
            0,
            1,
        )

        graph_decimal = (
            pynutil.delete("decimal {")
            + pynini.closure(delete_space)
            + optional_sign
            + decimal.numbers
            + pynini.closure(delete_space)
            + pynutil.delete("}")
        )

        graph_cardinal = (
            pynutil.delete("cardinal {")
            + pynini.closure(delete_space)
            + optional_sign
            + cardinal.numbers
            + pynini.closure(delete_space)
            + pynutil.delete("}")
        )

        unit = (
            pynutil.delete("units:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_CHAR - NEMO_SPACE, 1)
            + delete_double_quote
            + pynini.closure(delete_space)
        )
        unit @= pynini.cdrewrite(
            pynini.cross("\[SPACE\]", NEMO_SPACE), "", "", NEMO_SIGMA  # noqa: W605
        )  # For space separated measures.

        numbers_units = pynini.closure(delete_space) + unit
        numbers_graph = (graph_cardinal | graph_decimal) + numbers_units

        one_graph = (
            pynini.closure(delete_space) + pynutil.insert("1") + unit + pynutil.delete('cardinal { integer: "1" }')
        )

        graph = optional_prefix + (numbers_graph | one_graph)
        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
