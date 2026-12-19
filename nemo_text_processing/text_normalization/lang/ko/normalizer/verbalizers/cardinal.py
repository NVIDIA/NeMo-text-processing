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

from nemo_text_processing.text_normalization.base import Cardinal
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_NOT_QUOTE,
    TokenFst,
    delete_double_quote,
    delete_space,
)


class CardinalFst(Cardinal):
    """
    Finite state transducer for verbalizing cardinal, e.g.
        cardinal { negative: "true" integer: "23" } -> 마이너스 이십삼

    Args:
        deterministic: if True will provide a single transduction option,
            for False multiple options (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [["integer"], ["integer", "counter"], ["negative", "integer"], ["negative", "integer", "counter"]]

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="cardinal", deterministic=deterministic, weight=weight)

        self.optional_sign = pynini.cross("negative: \"true\"", "마이너스 ")
        if not deterministic:
            self.optional_sign |= pynini.cross("negative: \"true\"", "음수 ")
            self.optional_sign |= pynini.cross("negative: \"true\"", "- ")

        self.optional_sign = pynini.closure(self.optional_sign + pynini.closure(delete_space), 0, 1)

        # quoted: parses a quoted string value like "십", "명"
        quoted = (
            pynini.closure(delete_space) + delete_double_quote + pynini.closure(NEMO_NOT_QUOTE) + delete_double_quote
        )

        # integer: mandatory field
        integer = pynutil.delete("integer:") + quoted

        # counter: optional field (e.g., 명/개/살).
        counter = pynutil.delete("counter:") + quoted
        counter = pynini.closure(pynini.closure(delete_space) + counter, 0, 1)
        self.numbers = self.optional_sign + integer + counter

        delete_tokens = self.delete_tokens(self.numbers)
        self.fst = delete_tokens.optimize()
