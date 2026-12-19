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
    delete_field,
    delete_space,
    insert_space,
)


class DecimalFst(Decimal):
    """
    Finite state transducer for verbalizing decimal, e.g.
        decimal { negative: "true" integer_part: "tizenkét" fractional_part: "ötvenhatszázad" quantity: "milliárd" } -> mínusz tizenkét egész ötvenhatszázad milliárd

    Args:
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["fractional_part"],
        ["fractional_part", "preserve_order"],
        ["fractional_part", "quantity"],
        ["fractional_part", "quantity", "preserve_order"],
        ["integer_part"],
        ["integer_part", "fractional_part"],
        ["integer_part", "fractional_part", "preserve_order"],
        ["integer_part", "fractional_part", "quantity"],
        ["integer_part", "fractional_part", "quantity", "preserve_order"],
        ["integer_part", "preserve_order"],
        ["integer_part", "quantity"],
        ["integer_part", "quantity", "preserve_order"],
        ["negative", "fractional_part"],
        ["negative", "fractional_part", "preserve_order"],
        ["negative", "fractional_part", "quantity"],
        ["negative", "fractional_part", "quantity", "preserve_order"],
        ["negative", "integer_part"],
        ["negative", "integer_part", "fractional_part"],
        ["negative", "integer_part", "fractional_part", "preserve_order"],
        ["negative", "integer_part", "fractional_part", "quantity"],
        ["negative", "integer_part", "fractional_part", "quantity", "preserve_order"],
        ["negative", "integer_part", "preserve_order"],
        ["negative", "integer_part", "quantity"],
        ["negative", "integer_part", "quantity", "preserve_order"],
    ]

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="decimal", deterministic=deterministic, weight=weight)
        self.optional_sign = pynini.cross("negative: \"true\"", "mínusz ")
        self.optional_sign = pynini.closure(self.optional_sign + pynini.closure(delete_space), 0, 1)
        self.integer = (
            pynutil.delete("integer_part:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )
        self.optional_integer = pynini.closure(self.integer + pynini.closure(delete_space) + insert_space, 0, 1)
        self.fractional_default = (
            pynutil.delete("fractional_part:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )

        self.fractional = pynutil.insert("egész ") + self.fractional_default

        self.quantity = (
            pynutil.delete("quantity:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )
        self.optional_quantity = pynini.closure(pynini.closure(delete_space) + insert_space + self.quantity, 0, 1)

        graph = delete_field(
            self.optional_sign
            + (
                self.integer
                | (self.integer + pynini.closure(delete_space) + insert_space + self.quantity)
                | (self.optional_integer + self.fractional + self.optional_quantity)
            ),
            "preserve_order",
        )

        self.numbers = graph
        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
