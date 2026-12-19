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

from nemo_text_processing.text_normalization.base import Money
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_DIGIT_ARABIC,
    NEMO_NOT_QUOTE,
    TokenFst,
    delete_double_quote,
    delete_space,
)


class MoneyFst(Money):

    layout = [
        ["currency", "fractional_part"],
        ["currency", "integer_part"],
        ["currency", "integer_part", "fractional_part"],
        ["currency", "integer_part", "fractional_part", "quantity"],
        ["fractional_part", "currency_minor", "fraction_part", "currency_min"],
        ["integer_part", "currency_major"],
        ["integer_part", "currency_major", "fractional_part", "currency_min"],
        ["integer_part", "currency_major", "fractional_part", "currency_minor"],
        ["integer_part", "currency_major", "fractional_part", "currency_minor", "fraction_part", "currency_min"],
        ["integer_part", "currency_min"],
        ["integer_part", "currency_minor"],
    ]

    def __init__(self, weight: float = 0):
        super().__init__(name="money", weight=weight)

        currency_unit = pynutil.delete('currency: "') + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        number_unit = pynutil.delete('integer_part: "') + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        fraction_unit = pynutil.delete('fractional_part: "') + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        decimal_unit = (
            pynutil.insert(".")
            + pynutil.delete('fractional_part: "')
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
            + pynini.closure(delete_space)
            + pynutil.delete('quantity: "')
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )

        # regular money part
        graph_money_regular = (
            currency_unit
            + pynini.closure(delete_space)
            + number_unit
            + pynini.closure(delete_space)
            + pynutil.insert(".")
            + fraction_unit
        )
        graph_only_major_regular = currency_unit + pynini.closure(delete_space) + number_unit
        graph_only_minor_regular = currency_unit + pynini.closure(delete_space) + pynutil.insert("0.") + fraction_unit
        graph_large_money = (
            currency_unit + pynini.closure(delete_space) + number_unit + pynini.closure(delete_space) + decimal_unit
        )

        graph_regular = graph_money_regular | graph_only_major_regular | graph_only_minor_regular | graph_large_money

        major_symbol = pynini.accep("块")
        minor_symbol = pynini.accep("毛") | pynini.accep("角")
        lesser_symbol = pynini.accep("分")

        major_currency = pynutil.delete('currency_major: "') + major_symbol + delete_double_quote
        minor_currency = pynutil.delete('currency_minor: "') + minor_symbol + delete_double_quote
        lesser_currency = pynutil.delete('currency_min:"') + lesser_symbol + delete_double_quote

        graph_kuai = number_unit + pynini.closure(delete_space) + major_currency
        graph_mao = number_unit + pynini.closure(delete_space) + minor_currency
        graph_fen = number_unit + pynini.closure(delete_space) + lesser_currency

        graph_kuaimao = (
            graph_kuai + pynini.closure(delete_space) + fraction_unit + pynini.closure(delete_space) + minor_currency
        )
        graph_kuaifen = (
            graph_kuai + pynini.closure(delete_space) + fraction_unit + pynini.closure(delete_space) + lesser_currency
        )
        graph_maofen = (
            pynutil.delete('fractional_part: "')
            + pynini.closure(NEMO_DIGIT_ARABIC, 1)
            + delete_double_quote
            + pynini.closure(delete_space)
            + pynutil.delete('currency_minor: "')
            + minor_symbol
            + delete_double_quote
            + pynini.closure(delete_space)
            + pynutil.delete('fraction_part: "')
            + pynini.closure(NEMO_DIGIT_ARABIC, 1)
            + delete_double_quote
            + pynini.closure(delete_space)
            + pynutil.delete('currency_min: "')
            + lesser_symbol
            + delete_double_quote
        )

        graph_all = graph_kuai + pynini.closure(delete_space) + graph_maofen

        graph_mandarin = (
            (graph_kuai | graph_mao | graph_fen) | graph_kuaimao | graph_kuaifen | graph_maofen | graph_all
        )

        graph_verbalizer = graph_regular | pynutil.add_weight(graph_mandarin, -2.0)

        delete_tokens = self.delete_tokens(graph_verbalizer)
        self.fst = delete_tokens.optimize()
