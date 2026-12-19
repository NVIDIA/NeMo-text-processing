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
    NEMO_DIGIT_ARABIC,
    NEMO_NOT_QUOTE,
    TokenFst,
    delete_double_quote,
    delete_space,
)


class DecimalFst(Decimal):

    layout = [
        ["fractional_part"],
        ["fractional_part", "quantity"],
        ["integer_part"],
        ["integer_part", "fractional_part"],
        ["integer_part", "fractional_part", "quantity"],
        ["integer_part", "quantity"],
        ["negative"],
        ["negative", "fractional_part"],
        ["negative", "fractional_part", "quantity"],
        ["negative", "integer_part"],
        ["negative", "integer_part", "fractional_part"],
        ["negative", "integer_part", "fractional_part", "quantity"],
        ["negative", "integer_part", "quantity"],
        ["negative", "quantity"],
        ["quantity"],
    ]

    def __init__(self, weight: float = 0):
        super().__init__(name="decimal", weight=weight)

        # group numbers by three
        exactly_three_digits = NEMO_DIGIT_ARABIC**3
        at_most_three_digits = pynini.closure(NEMO_DIGIT_ARABIC, 1, 3)

        # insert a "," for every three numbers before decimal point
        space_every_three_integer = at_most_three_digits + (pynutil.insert(",") + exactly_three_digits).closure()

        # removing tokenizations, 'negative: '
        optional_sign = pynini.closure(
            pynutil.delete("negative: ")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.accep("-")
            + delete_double_quote
            + pynini.closure(delete_space)
        )

        # removing tokenzations, 'integer_part:'
        integer = (
            pynutil.delete("integer_part:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_DIGIT_ARABIC, 1)
            + delete_double_quote
        )
        integer = integer @ space_every_three_integer
        optional_integer = pynini.closure(integer + pynini.closure(delete_space), 0, 1)

        # removing tokenizations, 'fractionl_part'
        fractional = (
            pynutil.insert(".")
            + pynutil.delete("fractional_part:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )
        optional_fractional = pynini.closure(fractional + pynini.closure(delete_space), 0, 1)

        # removing tokenization, 'quantity:'
        quantity = (
            pynutil.delete("quantity:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )
        optional_quantity = pynini.closure(pynini.closure(delete_space) + quantity)

        # combining graphs removing tokenizations *3
        graph = (optional_integer + optional_fractional + optional_quantity).optimize()

        graph = optional_sign + graph  # add optional sign for negative number
        self.numebrs = graph
        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
