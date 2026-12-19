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

from nemo_text_processing.text_normalization.base import Range
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_CHAR,
    NEMO_SIGMA,
    NEMO_SPACE,
    TokenFst,
    delete_double_quote,
    delete_space,
)


class RangeFst(Range):
    """
    Finite state transducer for verbalizing Vietnamese ranges.
    Range tokens are already verbalized by the tagger, so this just extracts the content.
        e.g. tokens { name: "mười nghìn đến hai mười nghìn" } -> mười nghìn đến hai mười nghìn

    Args:
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [["name"]]

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="range", deterministic=deterministic, weight=weight)

        # Range content is already verbalized by the tagger, just extract it
        chars = pynini.closure(NEMO_CHAR - NEMO_SPACE, 1)
        char = (
            pynutil.delete("name:") + pynini.closure(delete_space) + delete_double_quote + chars + delete_double_quote
        )
        graph = char @ pynini.cdrewrite(pynini.cross(u"\u00a0", NEMO_SPACE), "", "", NEMO_SIGMA)

        self.fst = graph.optimize()
