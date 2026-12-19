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
from nemo_text_processing.text_normalization.base.graph_utils import (
    MIN_NEG_WEIGHT,
    NEMO_NOT_SPACE,
    TokenFst,
    convert_space,
)
from nemo_text_processing.text_normalization.lang.hi.normalizer.taggers.punctuation import PunctuationFst


class WordFst(Word):
    """
    Finite state transducer for classifying Hindi words.
        e.g. सोना -> tokens { name: "सोना" }

    Args:
        punctuation: PunctuationFst
        deterministic: if True will provide a single transduction option,
            for False multiple transductions are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    def __init__(self, punctuation: PunctuationFst, deterministic: bool = True, weight: float = 0):
        super().__init__(name="word", deterministic=deterministic, weight=weight)

        # Define Hindi characters and symbols using pynini.union
        HINDI_CHAR = pynini.union(
            *[chr(i) for i in range(0x0900, 0x0903 + 1)],  # Hindi vowels and consonants
            *[chr(i) for i in range(0x0905, 0x0939 + 1)],  # More Hindi characters
            *[chr(i) for i in range(0x093E, 0x094D + 1)],  # Hindi diacritics
        ).optimize()

        # Include punctuation in the graph
        punct = punctuation.graph
        default_graph = pynini.closure(pynini.difference(NEMO_NOT_SPACE, punct.project("input")), 1)
        symbols_to_exclude = (pynini.union("$", "€", "₩", "£", "¥", "#", "%") | punct).optimize()

        # Use HINDI_CHAR in the graph
        graph = pynini.closure(pynini.difference(HINDI_CHAR, symbols_to_exclude), 1)
        graph = pynutil.add_weight(graph, MIN_NEG_WEIGHT) | default_graph

        # Ensure no spaces around punctuation
        graph = pynini.closure(graph + pynini.closure(punct + graph, 0, 1))

        self.graph = graph @ convert_space
        self.fst = (pynutil.insert("name: \"") + self.graph + pynutil.insert("\"")).optimize()
