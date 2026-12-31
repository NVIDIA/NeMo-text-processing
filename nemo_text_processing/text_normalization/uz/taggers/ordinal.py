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

from nemo_text_processing.text_normalization.en.graph_utils import GraphFst


class OrdinalFst(GraphFst):
    """
    Finite state transducer for classifying ordinals, e.g.
        5-chi -> ordinal { integer: "besh" }
        3-inchi -> ordinal { integer: "uch" }

    The ordinal suffix (-inchi / -nchi) is added by the verbalizer.
    Ordinals written as a number and a hyphen followed by a word, e.g. "5-sinf" or "2025-yil",
    are handled in tokenize_and_classify through `hyphen_graph`.

    Args:
        cardinal: CardinalFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, cardinal: GraphFst, deterministic: bool = True):
        super().__init__(name="ordinal", kind="classify", deterministic=deterministic)

        cardinal_graph = cardinal.graph
        suffix = pynini.union("-inchi", "-nchi", "-chi")

        # number followed by a hyphen, e.g. "5-" in "5-sinf"
        self.hyphen_graph = (cardinal_graph + pynutil.delete("-")).optimize()
        hyphen_graph = pynutil.insert("integer: \"") + self.hyphen_graph + pynutil.insert("\"")
        self.hyphen_fst = self.add_tokens(hyphen_graph).optimize()

        graph = cardinal_graph + pynutil.delete(suffix)
        final_graph = pynutil.insert("integer: \"") + graph + pynutil.insert("\"")
        final_graph = self.add_tokens(final_graph)
        self.fst = final_graph.optimize()
