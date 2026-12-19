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

from nemo_text_processing.text_normalization.base import Word
from nemo_text_processing.text_normalization.base.graph_utils import NEMO_DIGIT_ARABIC, NEMO_NOT_SPACE, TokenFst


class WordFst(Word):
    """
    Finite state transducer for classifying Korean word.
    e.g. 이름 -> tokens { name: "이름" }
    """

    layout = [["name"]]

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="word", deterministic=deterministic, weight=weight)

        word_char = pynini.difference(NEMO_NOT_SPACE, NEMO_DIGIT_ARABIC)

        word = pynutil.insert('name: "')
        word += pynini.closure(word_char, 1)
        word += pynutil.insert('"')

        self.fst = word.optimize()
