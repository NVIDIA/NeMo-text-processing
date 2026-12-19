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

from nemo_text_processing.text_normalization.base import Ordinal
from nemo_text_processing.text_normalization.base.graph_utils import NEMO_SIGMA, TokenFst, get_abs_path


class OrdinalFst(Ordinal):
    """
    Finite state transducer for classifying ordinal in Hebrew
        e.g. ראשון -> ordinal { integer: "1" }

    Args:
        cardinal: CardinalFst
        weight: the grammar's weight in a UnionFst's union
    """

    def __init__(self, cardinal: TokenFst, weight: float = 0):
        super().__init__(name="ordinal", weight=weight)

        cardinal_graph = cardinal.graph_no_exception
        graph_digit = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.he.inverse_normalizer", "data/ordinals/digit.tsv"
            )
        )
        graph = NEMO_SIGMA + graph_digit

        self.graph = graph @ cardinal_graph

        final_graph = pynutil.insert('integer: "') + self.graph + pynutil.insert('"')
        final_graph = self.add_tokens(final_graph)
        self.fst = final_graph.optimize()
