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
from typing import List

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
    Finite state transducer for verbalizing a cardinal whose tagger already wrote the spoken form, e.g.
        cardinal { negative: "true" integer: "twenty three" } -> minus twenty three

    Args:
        minus: the word for a negative sign
        minus_alternatives: further words for a negative sign, used only when deterministic is False
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [["integer"], ["negative", "integer"]]

    def __init__(
        self, minus: str = "minus", minus_alternatives: List[str] = [], deterministic: bool = True, weight: float = 0
    ):
        super().__init__(name="cardinal", deterministic=deterministic, weight=weight)
        self.optional_sign = pynini.cross("negative: \"true\"", f"{minus} ")
        if not deterministic:
            for alternative in minus_alternatives:
                self.optional_sign |= pynini.cross("negative: \"true\"", f"{alternative} ")
        self.optional_sign = pynini.closure(self.optional_sign + pynini.closure(delete_space), 0, 1)
        self.integer = (
            pynini.closure(delete_space) + delete_double_quote + pynini.closure(NEMO_NOT_QUOTE) + delete_double_quote
        )
        self.numbers = self.optional_sign + pynutil.delete("integer:") + self.integer
        self.fst = self.delete_tokens(self.numbers).optimize()
