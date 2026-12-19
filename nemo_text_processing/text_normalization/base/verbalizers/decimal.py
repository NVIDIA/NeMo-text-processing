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

integer = pynutil.delete("integer: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
integer_part = pynutil.delete("integer_part: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
fractional_part = pynutil.delete("fractional_part: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote


class DecimalFst(Decimal):
    """
    Finite state transducer for verbalizing a decimal whose tagger already wrote the spoken parts, e.g.
        decimal { negative: "true" integer_part: "zwölf" fractional_part: "fünf null" quantity: "billionen" }
        -> minus zwölf komma fünf null billionen

    Args:
        minus: the word for a negative sign
        point: the word for the decimal point
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["integer_part", "fractional_part"],
        ["integer_part", "fractional_part", "field_order"],
        ["integer_part", "fractional_part", "field_order", "preserve_order"],
        ["integer_part", "fractional_part", "preserve_order"],
        ["integer_part", "fractional_part", "preserve_order", "field_order"],
        ["integer_part", "fractional_part", "quantity"],
        ["integer_part", "fractional_part", "quantity", "field_order"],
        ["integer_part", "fractional_part", "quantity", "field_order", "preserve_order"],
        ["integer_part", "fractional_part", "quantity", "preserve_order"],
        ["integer_part", "fractional_part", "quantity", "preserve_order", "field_order"],
        ["integer_part", "quantity"],
        ["integer_part", "quantity", "field_order"],
        ["integer_part", "quantity", "field_order", "preserve_order"],
        ["integer_part", "quantity", "preserve_order"],
        ["integer_part", "quantity", "preserve_order", "field_order"],
        ["negative", "integer_part", "fractional_part"],
        ["negative", "integer_part", "fractional_part", "field_order"],
        ["negative", "integer_part", "fractional_part", "field_order", "preserve_order"],
        ["negative", "integer_part", "fractional_part", "preserve_order"],
        ["negative", "integer_part", "fractional_part", "preserve_order", "field_order"],
        ["negative", "integer_part", "fractional_part", "quantity"],
        ["negative", "integer_part", "fractional_part", "quantity", "field_order"],
        ["negative", "integer_part", "fractional_part", "quantity", "field_order", "preserve_order"],
        ["negative", "integer_part", "fractional_part", "quantity", "preserve_order"],
        ["negative", "integer_part", "fractional_part", "quantity", "preserve_order", "field_order"],
        ["negative", "integer_part", "quantity"],
        ["negative", "integer_part", "quantity", "field_order"],
        ["negative", "integer_part", "quantity", "field_order", "preserve_order"],
        ["negative", "integer_part", "quantity", "preserve_order"],
        ["negative", "integer_part", "quantity", "preserve_order", "field_order"],
    ]

    def __init__(self, minus: str = "minus", point: str = "point", deterministic: bool = True, weight: float = 0):
        super().__init__(name="decimal", deterministic=deterministic, weight=weight)
        optional_sign = pynini.closure(
            pynini.cross("negative: \"true\"", f"{minus} ") + pynini.closure(delete_space), 0, 1
        )
        fractional = pynutil.insert(f" {point} ") + fractional_part
        quantity = (
            pynini.closure(delete_space)
            + insert_space
            + pynutil.delete("quantity: \"")
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )
        self.numbers = optional_sign + (
            integer_part + quantity
            | integer_part + pynini.closure(delete_space) + fractional + pynini.closure(quantity, 0, 1)
        )
        self.graph = (delete_field(self.numbers, "preserve_order")).optimize()
        self.fst = self.delete_tokens(self.graph).optimize()
