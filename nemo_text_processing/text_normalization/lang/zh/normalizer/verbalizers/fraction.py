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
    NEMO_NOT_QUOTE,
    TokenFst,
    delete_double_quote,
    delete_space,
)
from nemo_text_processing.text_normalization.base import Fraction


class FractionFst(Fraction):
    """
    Finite state transducer for verbalizing fraction e.g.
        tokens { fraction { denominator: "二" numerator: "一"} } -> 二分之一
        tokens { fraction { integer_part: "一" denominator: "二" numerator: "一" } } -> 一又二分之一
    """

    layout = [
        ["denominator", "integer_part"],
        ["denominator", "numerator"],
        ["integer_part", "denominator", "numerator"],
        ["negative", "denominator", "integer_part"],
        ["negative", "denominator", "numerator"],
        ["negative", "integer_part", "denominator", "numerator"],
        ["positive", "denominator", "integer_part"],
        ["positive", "denominator", "numerator"],
        ["positive", "integer_part", "denominator", "numerator"],
    ]

    def __init__(self, decimal: TokenFst, deterministic: bool = True, lm: bool = False, weight: float = 0):
        super().__init__(name="fraction", deterministic=deterministic, weight=weight)

        graph_decimal = decimal.decimal_component

        integer_part = (
            pynutil.delete("integer_part:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE)
            + pynutil.insert("又")
            + delete_double_quote
        )
        denominator_part = (
            pynutil.delete("denominator:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE)
            + delete_double_quote
        )
        numerator_part = (
            pynutil.delete("numerator:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE)
            + delete_double_quote
        )
        sign_part = (
            pynutil.delete("positive:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE)
            + delete_double_quote
        ) | (
            pynutil.delete("negative:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE)
            + delete_double_quote
        )

        graph_with_integer = (
            integer_part
            + pynini.closure(delete_space)
            + denominator_part
            + pynini.closure(delete_space)
            + pynutil.insert('分之')
            + numerator_part
        )
        graph_no_integer = denominator_part + pynini.closure(delete_space) + pynutil.insert('分之') + numerator_part
        graph = graph_with_integer | graph_no_integer

        graph_with_decimal = (
            denominator_part
            + pynini.closure(delete_space)
            + pynutil.insert('分之')
            + pynutil.delete("integer_part: \"")
            + pynini.closure(NEMO_NOT_QUOTE)
            + delete_double_quote
        )
        graph_with_sign = sign_part + pynini.closure(delete_space) + (graph | graph_with_decimal)

        final_graph = graph_with_sign | graph | graph_with_decimal
        self.fraction = final_graph

        delete_tokens = self.delete_tokens(final_graph)
        self.fst = delete_tokens.optimize()
