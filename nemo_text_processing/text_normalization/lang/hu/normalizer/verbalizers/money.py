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

from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_NOT_QUOTE,
    TokenFst,
    delete_double_quote,
    delete_field,
)
from nemo_text_processing.text_normalization.base import Money


class MoneyFst(Money):
    """
    Finite state transducer for verbalizing money, e.g.
        money { currency_maj: "euró" integer_part: "egy"} -> "egy euró"
        money { currency_maj: "euró" integer_part: "egy" fractional_part: "egy ezred"} -> "egy egész egy ezred euro"
        money { integer_part: "egy" currency_maj: "font" fractional_part: "negyven" preserve_order: true} -> "egy font negyven"
        money { integer_part: "egy" currency_maj: "font" fractional_part: "negyven" currency_min: "penny" preserve_order: true} -> "egy font negyven penny"
        money { fractional_part: "egy" currency_min: "penny" preserve_order: true} -> "egy penny"
        money { currency_maj: "font" integer_part: "nulla" fractional_part: "null eins" quantity: "millió"} -> "null egész egy század millió font"

    Args:
        decimal: TokenFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["fractional_part", "currency_maj"],
        ["fractional_part", "currency_maj", "preserve_order"],
        ["fractional_part", "currency_min"],
        ["fractional_part", "currency_min", "preserve_order"],
        ["fractional_part", "preserve_order", "currency_maj"],
        ["fractional_part", "quantity", "currency_maj"],
        ["fractional_part", "quantity", "currency_maj", "preserve_order"],
        ["fractional_part", "quantity", "preserve_order", "currency_maj"],
        ["integer_part", "currency_maj"],
        ["integer_part", "currency_maj", "fractional_part"],
        ["integer_part", "currency_maj", "fractional_part", "currency_min"],
        ["integer_part", "currency_maj", "fractional_part", "currency_min", "preserve_order"],
        ["integer_part", "currency_maj", "fractional_part", "preserve_order"],
        ["integer_part", "currency_maj", "preserve_order"],
        ["integer_part", "fractional_part", "currency_maj"],
        ["integer_part", "fractional_part", "currency_maj", "preserve_order"],
        ["integer_part", "fractional_part", "preserve_order", "currency_maj"],
        ["integer_part", "fractional_part", "quantity", "currency_maj"],
        ["integer_part", "fractional_part", "quantity", "currency_maj", "preserve_order"],
        ["integer_part", "fractional_part", "quantity", "preserve_order", "currency_maj"],
        ["integer_part", "preserve_order", "currency_maj"],
        ["integer_part", "quantity", "currency_maj"],
        ["integer_part", "quantity", "currency_maj", "preserve_order"],
        ["integer_part", "quantity", "preserve_order", "currency_maj"],
        ["negative", "fractional_part", "currency_maj"],
        ["negative", "fractional_part", "currency_maj", "preserve_order"],
        ["negative", "fractional_part", "preserve_order", "currency_maj"],
        ["negative", "fractional_part", "quantity", "currency_maj"],
        ["negative", "fractional_part", "quantity", "currency_maj", "preserve_order"],
        ["negative", "fractional_part", "quantity", "preserve_order", "currency_maj"],
        ["negative", "integer_part", "currency_maj"],
        ["negative", "integer_part", "currency_maj", "preserve_order"],
        ["negative", "integer_part", "fractional_part", "currency_maj"],
        ["negative", "integer_part", "fractional_part", "currency_maj", "preserve_order"],
        ["negative", "integer_part", "fractional_part", "preserve_order", "currency_maj"],
        ["negative", "integer_part", "fractional_part", "quantity", "currency_maj"],
        ["negative", "integer_part", "fractional_part", "quantity", "currency_maj", "preserve_order"],
        ["negative", "integer_part", "fractional_part", "quantity", "preserve_order", "currency_maj"],
        ["negative", "integer_part", "preserve_order", "currency_maj"],
        ["negative", "integer_part", "quantity", "currency_maj"],
        ["negative", "integer_part", "quantity", "currency_maj", "preserve_order"],
        ["negative", "integer_part", "quantity", "preserve_order", "currency_maj"],
    ]

    def __init__(self, decimal: TokenFst, deterministic: bool = True, weight: float = 0):
        super().__init__(name="money", deterministic=deterministic, weight=weight)

        keep_space = pynini.accep(" ")

        maj = pynutil.delete("currency_maj: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        min = pynutil.delete("currency_min: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote

        fractional_part = (
            pynutil.delete("fractional_part: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        )

        integer_part = pynutil.delete("integer_part: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        optional_add_and = pynini.closure(pynutil.insert("és "), 0, 1)

        #  *** currency_maj
        graph_integer = integer_part + keep_space + maj

        #  *** currency_maj + (***) | ((und) *** current_min)
        minor_part = fractional_part | (fractional_part + keep_space + min)
        if not deterministic:
            minor_part |= optional_add_and + fractional_part + keep_space + min
        graph_integer_with_minor = delete_field(
            integer_part + keep_space + maj + keep_space + minor_part, "preserve_order"
        )

        # *** komma *** currency_maj
        graph_decimal = decimal.numbers + keep_space + maj
        graph_decimal |= delete_field(decimal.numbers + keep_space + maj, "preserve_order")

        # *** current_min
        graph_minor = delete_field(fractional_part + keep_space + min, "preserve_order")

        graph = graph_integer | graph_integer_with_minor | graph_decimal | graph_minor

        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
