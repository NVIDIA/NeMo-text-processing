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

from nemo_text_processing.text_normalization.base import Cardinal
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_NOT_QUOTE,
    TokenFst,
    delete_double_quote,
    delete_space,
)


class CardinalFst(Cardinal):
    """
    Finite state transducer for verbalizing Vietnamese cardinal numbers, e.g.
        cardinal { negative: "true" integer: "hai mươi ba" } -> âm hai mươi ba
        cardinal { integer: "một trăm" } -> một trăm

    Args:
        deterministic: if True will provide a single transduction option,
            for False multiple options (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [["integer"], ["negative", "integer"]]

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="cardinal", deterministic=deterministic, weight=weight)

        # Handle negative sign - Vietnamese uses "âm" for negative numbers
        self.optional_sign = pynini.cross("negative: \"true\"", "âm ")
        if not deterministic:
            # Alternative ways to say negative in Vietnamese
            self.optional_sign |= pynini.cross("negative: \"true\"", "trừ ")
            self.optional_sign |= pynini.cross("negative: \"true\"", "âm ")

        self.optional_sign = pynini.closure(self.optional_sign + pynini.closure(delete_space), 0, 1)

        # Handle the integer part
        integer = pynini.closure(NEMO_NOT_QUOTE)

        self.integer = pynini.closure(delete_space) + delete_double_quote + integer + delete_double_quote
        integer = pynutil.delete("integer:") + self.integer

        # Combine negative sign with integer
        self.numbers = self.optional_sign + integer

        # Delete the token structure and create final FST
        delete_tokens = self.delete_tokens(self.numbers)
        self.fst = delete_tokens.optimize()
