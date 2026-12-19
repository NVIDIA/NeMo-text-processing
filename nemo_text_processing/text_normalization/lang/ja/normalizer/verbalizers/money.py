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
    delete_space,
)


class MoneyFst(Money):
    """
    Finite state transducer for verbalizing Japanese money.

    Example:
        money { integer_part: "百" currency_maj: "円" preserve_order: true } -> 百円
    """

    layout = [
        ["integer_part", "currency_maj"],
        ["integer_part", "currency_maj", "fractional_part", "currency_min"],
        ["integer_part", "currency_maj", "fractional_part", "currency_min", "preserve_order"],
        ["integer_part", "currency_maj", "preserve_order"],
        ["integer_part", "quantity", "currency_maj"],
        ["integer_part", "quantity", "currency_maj", "fractional_part", "currency_min"],
        ["integer_part", "quantity", "currency_maj", "fractional_part", "currency_min", "preserve_order"],
        ["integer_part", "quantity", "currency_maj", "preserve_order"],
    ]

    def __init__(self, decimal: TokenFst, deterministic: bool = True, weight: float = 0):
        super().__init__(name="money", deterministic=deterministic, weight=weight)

        field_value = pynini.closure(NEMO_NOT_QUOTE, 1)

        integer_part = pynutil.delete('integer_part: "') + field_value + delete_double_quote

        quantity = pynini.closure(
            pynini.closure(delete_space) + pynutil.delete('quantity: "') + field_value + delete_double_quote,
            0,
            1,
        )

        currency_major = (
            pynini.closure(delete_space) + pynutil.delete('currency_maj: "') + field_value + delete_double_quote
        )

        fractional_part = pynini.closure(
            pynini.closure(delete_space)
            + pynutil.delete('fractional_part: "')
            + field_value
            + delete_double_quote
            + pynini.closure(delete_space)
            + pynutil.delete('currency_min: "')
            + field_value
            + delete_double_quote,
            0,
            1,
        )

        graph = delete_field(integer_part + quantity + currency_major + fractional_part, "preserve_order")

        self.fst = self.delete_tokens(graph.optimize()).optimize()
