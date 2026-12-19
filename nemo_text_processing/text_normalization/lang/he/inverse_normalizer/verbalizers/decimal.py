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
    NEMO_DIGIT_ARABIC,
    NEMO_NOT_QUOTE,
    TokenFst,
    delete_double_quote,
    delete_space,
    insert_hyphen,
    insert_space,
)
from nemo_text_processing.text_normalization.lang.he.graph_utils import NEMO_ALPHA_HE


class DecimalFst(Decimal):
    """
    Finite state transducer for verbalizing decimal,
    e.g. decimal { integer_part: "0"  fractional_part: "33" } -> 0.33
    e.g. decimal { negative: "true" integer_part: "400"  fractional_part: "323" } -> -400.323
    e.g. decimal { integer_part: "4"  fractional_part: "5" quantity: "מיליון" } -> 4.5 מיליון

    """

    layout = [
        ["fractional_part"],
        ["fractional_part", "quantity"],
        ["integer_part"],
        ["integer_part", "fractional_part"],
        ["integer_part", "fractional_part", "quantity"],
        ["integer_part", "quantity"],
        ["morphosyntactic_features"],
        ["morphosyntactic_features", "fractional_part"],
        ["morphosyntactic_features", "fractional_part", "quantity"],
        ["morphosyntactic_features", "integer_part"],
        ["morphosyntactic_features", "integer_part", "fractional_part"],
        ["morphosyntactic_features", "integer_part", "fractional_part", "quantity"],
        ["morphosyntactic_features", "integer_part", "quantity"],
        ["morphosyntactic_features", "quantity"],
        ["negative"],
        ["negative", "fractional_part"],
        ["negative", "fractional_part", "quantity"],
        ["negative", "integer_part"],
        ["negative", "integer_part", "fractional_part"],
        ["negative", "integer_part", "fractional_part", "quantity"],
        ["negative", "integer_part", "quantity"],
        ["negative", "morphosyntactic_features"],
        ["negative", "morphosyntactic_features", "fractional_part"],
        ["negative", "morphosyntactic_features", "fractional_part", "quantity"],
        ["negative", "morphosyntactic_features", "integer_part"],
        ["negative", "morphosyntactic_features", "integer_part", "fractional_part"],
        ["negative", "morphosyntactic_features", "integer_part", "fractional_part", "quantity"],
        ["negative", "morphosyntactic_features", "integer_part", "quantity"],
        ["negative", "morphosyntactic_features", "quantity"],
        ["negative", "quantity"],
        ["quantity"],
    ]

    def __init__(self, weight: float = 0):
        super().__init__(name="decimal", weight=weight)
        optionl_sign = pynini.closure(pynini.cross('negative: "true"', "-") + pynini.closure(delete_space), 0, 1)

        # Need parser to group digits by threes
        exactly_three_digits = NEMO_DIGIT_ARABIC**3
        at_most_three_digits = pynini.closure(NEMO_DIGIT_ARABIC, 1, 3)

        # Thousands separator
        group_by_threes = at_most_three_digits + (pynutil.insert(",") + exactly_three_digits).closure()

        integer = (
            pynutil.delete("integer_part:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )

        integer = integer @ group_by_threes

        optional_integer = pynini.closure(integer + pynini.closure(delete_space), 0, 1)

        fractional = (
            pynutil.insert(".")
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

        # Keep the prefix if exists and add a dash
        optional_prefix = pynini.closure(
            pynutil.delete("morphosyntactic_features:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_ALPHA_HE, 1)
            + insert_hyphen
            + delete_double_quote
            + pynini.closure(delete_space),
            0,
            1,
        )

        graph = optional_prefix + optional_integer + optional_fractional + optional_quantity
        self.numbers = graph
        graph = optionl_sign + graph
        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
