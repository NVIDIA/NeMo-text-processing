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

from nemo_text_processing.text_normalization.base import Decimal
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_NOT_QUOTE,
    TokenFst,
    delete_double_quote,
    delete_space,
    insert_space,
)


class DecimalFst(Decimal):
    """
    Finite state transducer for verbalizing decimal,
        e.g. decimal { negative: "true" integer_part: "1" morphosyntactic_features: ","  fractional_part: "26" } -> -1,26
        e.g. decimal { negative: "true" integer_part: "1" morphosyntactic_features: "."  fractional_part: "26" } -> -1.26
        e.g. decimal { negative: "false" integer_part: "1" morphosyntactic_features: ","  fractional_part: "26" quantity: "millón" } -> 1,26 millón
        e.g. decimal { negative: "false" integer_part: "2" quantity: "millones" } -> 2 millones
    """

    layout = [
        ["integer_part"],
        ["integer_part", "morphosyntactic_features", "fractional_part"],
        ["integer_part", "morphosyntactic_features", "fractional_part", "quantity"],
        ["integer_part", "quantity"],
        ["morphosyntactic_features", "fractional_part"],
        ["morphosyntactic_features", "fractional_part", "quantity"],
        ["negative"],
        ["negative", "integer_part"],
        ["negative", "integer_part", "morphosyntactic_features", "fractional_part"],
        ["negative", "integer_part", "morphosyntactic_features", "fractional_part", "quantity"],
        ["negative", "integer_part", "quantity"],
        ["negative", "morphosyntactic_features", "fractional_part"],
        ["negative", "morphosyntactic_features", "fractional_part", "quantity"],
        ["negative", "quantity"],
        ["quantity"],
    ]

    def __init__(self, weight: float = 0):
        super().__init__(name="decimal", weight=weight)
        optionl_sign = pynini.closure(pynini.cross("negative: \"true\"", "-") + pynini.closure(delete_space), 0, 1)
        integer = (
            pynutil.delete("integer_part:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )
        optional_integer = pynini.closure(integer + pynini.closure(delete_space), 0, 1)

        decimal_point = pynini.cross("morphosyntactic_features: \",\"", ",")
        decimal_point |= pynini.cross("morphosyntactic_features: \".\"", ".")

        fractional = (
            decimal_point
            + pynini.closure(delete_space)
            + pynutil.delete("fractional_part:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )
        optional_fractional = pynini.closure(fractional + pynini.closure(delete_space), 0, 1)
        quantity = (
            pynutil.delete("quantity:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )
        optional_quantity = pynini.closure(insert_space + quantity + pynini.closure(delete_space), 0, 1)
        graph = optional_integer + optional_fractional + optional_quantity
        self.numbers = graph
        graph = optionl_sign + graph
        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
