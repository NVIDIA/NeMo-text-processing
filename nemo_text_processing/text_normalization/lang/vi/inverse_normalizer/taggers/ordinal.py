# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# Copyright 2015 and onwards Google, Inc.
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
from nemo_text_processing.text_normalization.base.graph_utils import TokenFst, get_abs_path, insert_space
from nemo_text_processing.text_normalization.lang.vi.graph_utils import delete_space


class OrdinalFst(Ordinal):
    """
    Finite state transducer for classifying ordinal
        e.g. thứ nhất -> ordinal { integer: "1" }
    """

    layout = [["integer"]]

    def __init__(self, weight: float = 0):
        super().__init__(name="ordinal", weight=weight)

        graph_digit = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.vi.inverse_normalizer", "data/ordinals/digit.tsv"
            )
        )
        graph_ordinal = pynini.cross("thứ", "")
        graph = graph_digit

        self.graph = graph
        final_graph = (
            pynutil.insert('integer:')
            + insert_space
            + pynutil.insert('"')
            + graph_ordinal
            + pynini.closure(delete_space)
            + self.graph
            + pynutil.insert('"')
        )
        final_graph = self.add_tokens(final_graph)
        self.fst = final_graph.optimize()
