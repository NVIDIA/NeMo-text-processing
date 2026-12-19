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
    delete_extra_space,
    delete_space,
)


class MoneyFst(Money):
    """
    Finite state transducer for verbalizing money, e.g.
        money { integer_part: "12" fractional_part: "05" currency: "$" } -> 12.05 $

    Args:
        decimal: DecimalFst
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["currency"],
        ["fractional_part", "currency"],
        ["fractional_part", "quantity", "currency"],
        ["integer_part", "currency"],
        ["integer_part", "fractional_part", "currency"],
        ["integer_part", "fractional_part", "quantity", "currency"],
        ["integer_part", "quantity", "currency"],
        ["quantity", "currency"],
    ]

    def __init__(self, decimal: TokenFst, weight: float = 0):
        super().__init__(name="money", weight=weight)
        unit = (
            pynutil.delete("currency:")
            + delete_extra_space
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )
        graph = decimal.numbers + pynini.closure(delete_space) + unit
        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
