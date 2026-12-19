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
    delete_field,
    delete_space,
)
from nemo_text_processing.text_normalization.lang.sv.graph_utils import ensure_space


class DecimalFst(Decimal):
    """
    Finite state transducer for verbalizing decimal, e.g.
        decimal { negative: "true" integer_part: "12"  fractional_part: "5006" quantity: "biljoner" } -> -12,5006 biljoner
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
        ["negative", "integer_part"],
        ["negative", "integer_part", "fractional_part"],
        ["negative", "integer_part", "fractional_part", "preserve_order"],
        ["negative", "integer_part", "fractional_part", "quantity"],
        ["negative", "integer_part", "fractional_part", "quantity", "preserve_order"],
        ["negative", "integer_part", "preserve_order"],
        ["negative", "integer_part", "quantity"],
        ["negative", "integer_part", "quantity", "preserve_order"],
        ["quantity"],
        ["quantity", "preserve_order"],
    ]

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="decimal", deterministic=deterministic, weight=weight)
        optional_sign = pynini.closure(pynini.cross("negative: \"true\"", "-") + pynini.closure(delete_space), 0, 1)
        integer = pynutil.delete("integer_part: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        fractional = pynutil.delete("fractional_part: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        quantity = pynutil.delete("quantity: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote

        number = pynini.union(
            optional_sign + integer,
            optional_sign + integer + pynini.cross(" ", ",") + fractional,
            pynutil.insert(",") + fractional,
        )
        number_quantity = number + ensure_space + quantity

        graph = (number | number_quantity | quantity).optimize()
        self.graph = graph
        graph = delete_field(self.graph, "preserve_order")
        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
