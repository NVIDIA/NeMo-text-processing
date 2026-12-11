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
    delete_preserve_order,
    delete_space,
    insert_space,
)


class DecimalFst(TokenFst):
    """
    Finite state transducer for verbalizing a decimal whose tagger already wrote the spoken parts, e.g.
        decimal { negative: "true" integer_part: "zwölf" fractional_part: "fünf null" quantity: "billionen" }
        -> minus zwölf komma fünf null billionen

    Args:
        minus: the word for a negative sign
        point: the word for the decimal point
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, minus: str = "minus", point: str = "point", deterministic: bool = True, weight: float = 0):
        super().__init__(name="decimal", deterministic=deterministic, weight=weight)
        optional_sign = pynini.closure(pynini.cross("negative: \"true\"", f"{minus} ") + delete_space, 0, 1)
        integer = pynutil.delete("integer_part: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + pynutil.delete("\"")
        fractional = (
            pynutil.insert(f" {point} ")
            + pynutil.delete("fractional_part: \"")
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + pynutil.delete("\"")
        )
        quantity = (
            delete_space
            + insert_space
            + pynutil.delete("quantity: \"")
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + pynutil.delete("\"")
        )
        self.numbers = optional_sign + (
            integer + quantity | integer + delete_space + fractional + pynini.closure(quantity, 0, 1)
        )
        self.graph = (self.numbers + delete_preserve_order).optimize()
        self.fst = self.delete_tokens(self.graph).optimize()
