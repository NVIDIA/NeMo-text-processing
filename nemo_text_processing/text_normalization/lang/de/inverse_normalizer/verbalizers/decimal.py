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
    insert_space,
)
from nemo_text_processing.text_normalization.base.verbalizers.decimal import fractional_part, integer_part
from nemo_text_processing.text_normalization.lang.de.normalizer.taggers.decimal import quantities


class DecimalFst(Decimal):
    """
    Finite state transducer for verbalizing decimal, e.g.
        decimal { negative: "true" integer_part: "12"  fractional_part: "5006" quantity: "billion" } -> -12.5006 billion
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
        ["negative"],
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
        ["negative", "preserve_order"],
        ["negative", "quantity"],
        ["negative", "quantity", "preserve_order"],
        ["preserve_order"],
        ["quantity"],
        ["quantity", "preserve_order"],
    ]

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="decimal", deterministic=deterministic, weight=weight)
        delete_space = pynutil.delete(" ")
        optional_sign = pynini.closure(
            pynutil.delete("negative: \"") + NEMO_NOT_QUOTE + delete_double_quote + delete_space, 0, 1
        )
        optional_integer = pynini.closure(integer_part, 0, 1)
        optional_fractional = pynini.closure(delete_space + pynutil.insert(",") + fractional_part, 0, 1)
        optional_quantity = pynini.closure(
            delete_space + insert_space + pynutil.delete("quantity: \"") + quantities + delete_double_quote, 0, 1
        )
        graph = (optional_integer + optional_fractional + optional_quantity).optimize()
        self.numbers = optional_sign + graph
        graph = delete_field(self.numbers, "preserve_order")
        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
