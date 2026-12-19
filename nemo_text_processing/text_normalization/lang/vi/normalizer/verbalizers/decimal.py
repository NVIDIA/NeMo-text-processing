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
from nemo_text_processing.text_normalization.lang.vi.graph_utils import NEMO_COMMA_VI


class DecimalFst(Decimal):
    """
    Finite state transducer for verbalizing Vietnamese decimal numbers, e.g.
        decimal { negative: "true" integer_part: "mười hai" fractional_part: "năm" quantity: "tỷ" } -> âm mười hai phẩy năm tỷ
        decimal { integer_part: "tám trăm mười tám" fractional_part: "ba không ba" } -> tám trăm mười tám phẩy ba không ba
        decimal { integer_part: "không" fractional_part: "hai" quantity: "triệu" } -> không phẩy hai triệu

    Args:
        cardinal: CardinalFst instance for handling integer verbalization
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["fractional_part"],
        ["integer_part"],
        ["integer_part", "fractional_part"],
        ["integer_part", "fractional_part", "quantity"],
        ["integer_part", "quantity"],
        ["negative", "fractional_part"],
        ["negative", "integer_part"],
        ["negative", "integer_part", "fractional_part"],
        ["negative", "integer_part", "fractional_part", "quantity"],
        ["negative", "integer_part", "quantity"],
    ]

    def __init__(self, cardinal, deterministic: bool = True, weight: float = 0):
        super().__init__(name="decimal", deterministic=deterministic, weight=weight)

        # Basic components
        integer = pynutil.delete("integer_part:") + cardinal.integer
        fractional = (
            pynutil.delete("fractional_part:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )
        quantity = (
            pynutil.delete("quantity:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )

        # Negative handling
        negative = pynini.cross("negative: \"true\"", "âm ")
        if not deterministic:
            negative |= pynini.cross("negative: \"true\"", "trừ ")
        optional_negative = pynini.closure(negative + pynini.closure(delete_space), 0, 1)

        # Simple patterns
        simple_integer = integer

        integer_with_quantity = integer + pynini.closure(delete_space) + insert_space + quantity

        decimal_with_comma = (
            integer
            + pynini.closure(delete_space)
            + insert_space
            + pynutil.insert(NEMO_COMMA_VI)
            + insert_space
            + fractional
        )

        decimal_with_quantity = (
            integer
            + pynini.closure(delete_space)
            + insert_space
            + pynutil.insert(NEMO_COMMA_VI)
            + insert_space
            + fractional
            + pynini.closure(delete_space)
            + insert_space
            + quantity
        )

        fractional_only = (
            pynini.closure(integer + pynini.closure(delete_space) + insert_space, 0, 1)
            + pynutil.insert(NEMO_COMMA_VI)
            + insert_space
            + fractional
        )

        # Group all patterns
        all_patterns = pynini.union(
            simple_integer, integer_with_quantity, decimal_with_comma, decimal_with_quantity, fractional_only
        )

        # Combine with negative handling
        graph = optional_negative + all_patterns

        self.numbers = graph
        self.fst = self.delete_tokens(graph).optimize()
