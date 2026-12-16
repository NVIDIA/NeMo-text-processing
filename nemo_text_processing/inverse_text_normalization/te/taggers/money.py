# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from nemo_text_processing.inverse_text_normalization.te.graph_utils import (
    NEMO_TE_DIGIT,
    NEMO_TE_ZERO,
    GraphFst,
    delete_extra_space,
)
from nemo_text_processing.inverse_text_normalization.te.utils import get_abs_path


class MoneyFst(GraphFst):
    """
    Finite state transducer for classifying Telugu money expressions.

    Args:
        cardinal: Cardinal graph used to classify Telugu integer and
            fractional number expressions.

    Examples:
        పది రూపాయలు
        money { integer_part: "౧౦" currency_maj: "₹" }

        పది రూపాయలు యాభై పైసలు
        money { integer_part: "౧౦" currency_maj: "₹"
                fractional_part: "౫౦" currency_min: "₹" }
    """

    def __init__(self, cardinal: GraphFst):
        super().__init__(name="money", kind="classify")

        cardinal_graph = cardinal.graph_no_exception

        currency_graph = pynini.string_file(get_abs_path("data/money/currency.tsv")).optimize()

        denomination_graph = pynini.string_file(get_abs_path("data/money/denominations.tsv")).optimize()

        minor_one_digit = cardinal_graph @ NEMO_TE_DIGIT
        minor_two_digits = cardinal_graph @ (NEMO_TE_DIGIT + NEMO_TE_DIGIT)

        fractional_graph = pynini.union(
            NEMO_TE_ZERO + minor_one_digit,
            minor_two_digits,
        ).optimize()

        self.integer = pynutil.insert('integer_part: "') + cardinal_graph + pynutil.insert('"')

        self.fractional = pynutil.insert('fractional_part: "') + fractional_graph + pynutil.insert('"')

        self.currency_major = pynutil.insert('currency_maj: "') + currency_graph + pynutil.insert('"')

        self.currency_minor = pynutil.insert('currency_min: "') + denomination_graph + pynutil.insert('"')

        graph_currency_cardinal = self.integer + delete_extra_space + self.currency_major

        graph_rupay_and_paisa = (
            graph_currency_cardinal + delete_extra_space + self.fractional + delete_extra_space + self.currency_minor
        )

        graph_minor_only = self.fractional + delete_extra_space + self.currency_minor

        graph = pynini.union(
            graph_currency_cardinal,
            graph_rupay_and_paisa,
            graph_minor_only,
        )

        self.graph = graph.optimize()
        self.fst = self.add_tokens(self.graph).optimize()
