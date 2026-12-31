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

from nemo_text_processing.text_normalization.en.graph_utils import NEMO_NOT_QUOTE, GraphFst


class OrdinalFst(GraphFst):
    """
    Finite state transducer for verbalizing ordinals, e.g.
        ordinal { integer: "besh" } -> beshinchi
        ordinal { integer: "ikki" } -> ikkinchi
        ordinal { integer: "bir ming toʻqqiz yuz toʻqson" } -> bir ming toʻqqiz yuz toʻqsoninchi

    The suffix is -nchi after a vowel and -inchi after a consonant.

    Args:
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, deterministic: bool = True):
        super().__init__(name="ordinal", kind="verbalize", deterministic=deterministic)

        vowel = pynini.union("a", "e", "i", "o", "u")
        consonant = NEMO_NOT_QUOTE - vowel
        suffix = (pynini.closure(NEMO_NOT_QUOTE) + vowel + pynutil.insert("nchi")) | (
            pynini.closure(NEMO_NOT_QUOTE) + consonant + pynutil.insert("inchi")
        )

        graph = pynutil.delete("integer: \"") + (pynini.closure(NEMO_NOT_QUOTE, 1) @ suffix) + pynutil.delete("\"")
        self.fst = self.delete_tokens(graph).optimize()
