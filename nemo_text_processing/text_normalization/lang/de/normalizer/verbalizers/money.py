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
    NEMO_NOT_QUOTE,
    TokenFst,
    delete_double_quote,
    delete_field,
)


class MoneyFst(Money):
    """
    Finite state transducer for verbalizing money, e.g.
        money { currency_maj: "euro" integer_part: "ein"} -> "ein euro"
        money { currency_maj: "euro" integer_part: "eins" fractional_part: "null null eins"} -> "eins komma null null eins euro"
        money { integer_part: "ein" currency_maj: "pfund" fractional_part: "vierzig" preserve_order: true} -> "ein pfund vierzig"
        money { integer_part: "ein" currency_maj: "pfund" fractional_part: "vierzig" currency_min: "pence" preserve_order: true} -> "ein pfund vierzig pence"
        money { fractional_part: "ein" currency_min: "penny" preserve_order: true} -> "ein penny"
        money { currency_maj: "pfund" integer_part: "null" fractional_part: "null eins" quantity: "million"} -> "null komma null eins million pfund"

    Args:
        decimal: TokenFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["decimal", "currency_maj"],
        ["fractional_part", "currency_min"],
        ["fractional_part", "currency_min", "field_order"],
        ["fractional_part", "currency_min", "field_order", "preserve_order"],
        ["fractional_part", "currency_min", "preserve_order"],
        ["fractional_part", "currency_min", "preserve_order", "field_order"],
        ["integer_part", "currency_maj"],
        ["integer_part", "currency_maj", "fractional_part"],
        ["integer_part", "currency_maj", "fractional_part", "currency_min"],
        ["integer_part", "currency_maj", "fractional_part", "currency_min", "field_order"],
        ["integer_part", "currency_maj", "fractional_part", "currency_min", "field_order", "preserve_order"],
        ["integer_part", "currency_maj", "fractional_part", "currency_min", "preserve_order"],
        ["integer_part", "currency_maj", "fractional_part", "currency_min", "preserve_order", "field_order"],
        ["integer_part", "currency_maj", "fractional_part", "field_order"],
        ["integer_part", "currency_maj", "fractional_part", "field_order", "preserve_order"],
        ["integer_part", "currency_maj", "fractional_part", "preserve_order"],
        ["integer_part", "currency_maj", "fractional_part", "preserve_order", "field_order"],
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
        optional_add_and = pynini.closure(pynutil.insert("und "), 0, 1)

        #  *** currency_maj
        graph_integer = integer_part + keep_space + maj

        #  *** currency_maj + (***) | ((und) *** current_min)
        graph_integer_with_minor = delete_field(
            integer_part
            + keep_space
            + maj
            + keep_space
            + (fractional_part | (optional_add_and + fractional_part + keep_space + min)),
            "preserve_order",
        )

        # *** komma *** currency_maj
        graph_decimal = decimal.fst + keep_space + maj

        # *** current_min
        graph_minor = delete_field(fractional_part + keep_space + min, "preserve_order")

        graph = graph_integer | graph_integer_with_minor | graph_decimal | graph_minor

        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
