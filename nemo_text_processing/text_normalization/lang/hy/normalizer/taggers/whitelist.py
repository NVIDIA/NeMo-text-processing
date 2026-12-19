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

from nemo_text_processing.text_normalization.base import Whitelist
from nemo_text_processing.text_normalization.base.graph_utils import TokenFst, convert_space, get_abs_path, load_labels


class WhiteListFst(Whitelist):
    """
    Finite state transducer for classifying whitelist, e.g.
        մ.թ.ա. -> tokens { name: "մեր թվարկությունից առաջ" }
    This class has highest priority among all classifier grammars. Whitelisted tokens are defined and loaded from "data/whitelist.tsv".

    Args:
        input_file: path to a file with whitelist replacements
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        input_case: accepting either "lower_cased" or "cased" input.
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [["name"]]

    def __init__(self, input_case: str, deterministic: bool = True, input_file: str = None, weight: float = 0):
        super().__init__(name="whitelist", deterministic=deterministic, weight=weight)

        def _get_whitelist_graph(file):
            whitelist = load_labels(file)
            whitelist = [[x, y] for x, y in whitelist]

            graph = pynini.string_map(whitelist)
            return graph

        whitelist = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.hy.normalizer", "data/whitelist.tsv")
        )
        if input_file:
            whitelist_provided = _get_whitelist_graph(input_file)
            whitelist |= whitelist_provided

        graph = pynutil.insert("name: \"") + (whitelist @ convert_space) + pynutil.insert("\"")
        self.fst = graph.optimize()
