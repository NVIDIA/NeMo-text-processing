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

from nemo_text_processing.text_normalization.base.graph_utils import NEMO_SPACE, TokenFst, get_abs_path, insert_space
from nemo_text_processing.text_normalization.base import Ordinal


class OrdinalFst(Ordinal):
    """
    Finite state transducer for classifying ordinal
                "2e" -> ordinal { integer: "deux" morphosyntactic_features: "ième" }
    This grammar covers from single digits to hundreds of billions ("milliardième" in French).
    This FST also records the ending of the ordinal (called "morphosyntactic_features").
    Args:
        cardinal: CardinalFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [["integer", "morphosyntactic_features"]]

    def __init__(self, cardinal: TokenFst, deterministic: bool = True, weight: float = 0):
        super().__init__(name="ordinal", deterministic=deterministic, weight=weight)

        numbers = cardinal.all_nums_no_tokens
        numbers_graph = pynutil.insert("integer: \"") + numbers + pynutil.insert("\"")

        suffixes = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.fr.normalizer", "data/ordinals/suffixes.tsv")
        )
        suffixes_graph = pynutil.insert("morphosyntactic_features: \"") + suffixes + pynutil.insert("\"")

        final_graph = numbers_graph + insert_space + suffixes_graph
        self.graph = final_graph

        final_graph = self.add_tokens(final_graph)
        self.fst = final_graph.optimize()
