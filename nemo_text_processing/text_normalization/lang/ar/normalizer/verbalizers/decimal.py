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

from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_NOT_QUOTE,
    TokenFst,
    delete_double_quote,
    delete_space,
)
from nemo_text_processing.text_normalization.base import Decimal


class DecimalFst(Decimal):
    """
    Finite state transducer for verbalizing decimal, e.g.
        decimal { integer_part: "ثلاث مئة وواحد وعشرون" fractional_part: "وسبعة من عشرة" } ->
            ثلاث مئة وواحد وعشرون وسبعة من عشرة

    Args:
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["integer_part", "fractional_part"],
        ["integer_part", "fractional_part", "quantity"],
        ["negative", "integer_part", "fractional_part"],
        ["negative", "integer_part", "fractional_part", "quantity"],
    ]

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="decimal", deterministic=deterministic, weight=weight)

        optional_sign = pynini.closure(pynini.cross("negative: \"true\" ", "سالب"), 0, 1)
        integer = pynutil.delete(" \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        integer_part = pynutil.delete("integer_part:") + integer
        fractional_part = pynutil.delete("fractional_part:") + integer
        optional_quantity_part = pynini.closure(
            pynini.accep(" ")
            + pynutil.delete("quantity: \"")
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote,
            0,
            1,
        )

        self.graph = (
            optional_sign
            + integer_part
            + pynini.accep(" ")
            + fractional_part
            + optional_quantity_part
            + pynini.closure(delete_space)
        )
        delete_tokens = self.delete_tokens(self.graph)
        self.fst = delete_tokens.optimize()
