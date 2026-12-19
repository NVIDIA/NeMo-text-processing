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
    insert_space,
)
from nemo_text_processing.text_normalization.base import Decimal


class DecimalFst(Decimal):

    layout = [["integer_part", "fractional_part"], ["negative", "integer_part", "fractional_part"]]

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="decimal", deterministic=deterministic, weight=weight)

        # Extract integer part
        integer_part = pynutil.delete('integer_part: "') + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote

        # Extract fractional part and prepend "점"
        fractional_part = (
            pynutil.delete('fractional_part: "')
            + pynutil.insert("점")
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )

        # Verbalize decimal number without sign
        decimal_positive = integer_part + pynutil.delete(" ") + fractional_part

        # Handle negative sign
        negative_sign = (
            pynutil.delete('negative: "') + pynini.accep("마이너스") + delete_double_quote + pynutil.delete(" ")
        )

        # Combine positive and negative cases
        decimal = decimal_positive | (negative_sign + insert_space + decimal_positive)

        delete_tokens = self.delete_tokens(decimal)
        self.fst = delete_tokens.optimize()
