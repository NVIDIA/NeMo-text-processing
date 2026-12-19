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

from nemo_text_processing.text_normalization.base import Decimal
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_NOT_QUOTE,
    TokenFst,
    delete_double_quote,
    delete_space,
)


class DecimalFst(Decimal):
    """
    Finite state transducer for verbalizing decimal, e.g.
        decimal { integer_part: "零" fractional_part: "五" } -> 零点五
        decimal { integer_part: "零" fractional_part: "五" quantity: "万" } -> 零点五万
        decimal { positive: "正" integer_part: "零" fractional_part: "五" quantity: "万" } -> 正零点五万
    """

    layout = [
        ["integer_part", "fractional_part"],
        ["integer_part", "fractional_part", "quantity"],
        ["negative", "integer_part", "fractional_part"],
        ["negative", "integer_part", "fractional_part", "quantity"],
    ]

    def __init__(self, deterministic: bool = True, lm: bool = False, weight: float = 0):
        super().__init__(name="decimal", deterministic=deterministic, weight=weight)

        integer = pynutil.delete("integer_part: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote

        fractional = pynutil.delete("fractional_part: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote

        quantity = (
            pynutil.delete("quantity:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )

        sign = pynini.closure(
            pynutil.delete("negative:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.accep("负")
            + delete_double_quote
        )

        graph = integer + pynini.closure(delete_space) + pynutil.insert("点") + fractional
        self.decimal_regular = graph
        graph_quantity = graph + pynini.closure(delete_space) + quantity
        graph_regular = graph | graph_quantity

        graph_sign = sign + pynini.closure(delete_space) + graph_regular

        final_graph = graph_regular | graph_sign
        self.decimal_component = final_graph

        delete_tokens = self.delete_tokens(final_graph)
        self.fst = delete_tokens.optimize()
