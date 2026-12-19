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

from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_CHAR,
    NEMO_SIGMA,
    TokenFst,
    delete_double_quote,
    delete_space,
)
from nemo_text_processing.text_normalization.lang.he.graph_utils import NEMO_ALPHA_HE
from nemo_text_processing.text_normalization.base import Whitelist


class WhiteListFst(Whitelist):
    """
    Finite state transducer for verbalizing whitelist
        e.g. tokens { name: "mrs." } -> mrs.
    """

    layout = [["name"]]

    def __init__(self, weight: float = 0):
        super().__init__(name="whitelist", weight=weight)
        # Keep the prefix if exists and add a dash
        optional_prefix = pynini.closure(
            pynutil.delete("morphosyntactic_features:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_ALPHA_HE, 1)
            + delete_double_quote
            + pynini.closure(delete_space),
            0,
            1,
        )
        graph = (
            pynutil.delete("name:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_CHAR - " ", 1)
            + delete_double_quote
        )
        graph = graph @ pynini.cdrewrite(pynini.cross("\u00a0", " "), "", "", NEMO_SIGMA)
        final_graph = optional_prefix + graph
        self.fst = final_graph.optimize()
