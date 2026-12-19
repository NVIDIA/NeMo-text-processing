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

from nemo_text_processing.text_normalization.base.graph_utils import TokenFst, convert_space, get_abs_path, load_labels
from nemo_text_processing.text_normalization.base import Whitelist


class WhiteListFst(Whitelist):
    """
    Finite state transducer for classifying whitelist, e.g.
        "s:t" -> tokens { name: "sankt" }
    This class has highest priority among all classifier grammars. Whitelisted tokens are defined and loaded from "data/whitelist.tsv".

    Args:
        input_case: accepting either "lower_cased" or "cased" input.
        deterministic: if True will provide a single transduction option,
            for False multiple options (used for audio-based normalization)
        input_file: path to a file with whitelist replacements
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [["name"]]

    def __init__(self, input_case: str, deterministic: bool = True, input_file: str = None, weight: float = 0):
        super().__init__(name="whitelist", deterministic=deterministic, weight=weight)

        def _get_whitelist_graph(input_case, file):
            whitelist = load_labels(file)
            if input_case == "lower_cased":
                whitelist = [[x[0].lower()] + x[1:] for x in whitelist]
            graph = pynini.string_map(whitelist)
            return graph

        graph = _get_whitelist_graph(
            input_case,
            get_abs_path("nemo_text_processing.text_normalization.lang.sv.normalizer", "data/whitelist.tsv"),
        )
        if not deterministic and input_case != "lower_cased":
            graph |= pynutil.add_weight(
                _get_whitelist_graph(
                    "lower_cased",
                    get_abs_path("nemo_text_processing.text_normalization.lang.sv.normalizer", "data/whitelist.tsv"),
                ),
                weight=0.0001,
            )

        if input_file:
            whitelist_provided = _get_whitelist_graph(input_case, input_file)
            if not deterministic:
                graph |= whitelist_provided
            else:
                graph = whitelist_provided

        if not deterministic:
            units_graph = _get_whitelist_graph(
                input_case,
                file=get_abs_path(
                    "nemo_text_processing.text_normalization.lang.sv.normalizer", "data/measure/unit.tsv"
                ),
            )
            units_graph |= _get_whitelist_graph(
                input_case,
                file=get_abs_path(
                    "nemo_text_processing.text_normalization.lang.sv.normalizer", "data/measure/unit_neuter.tsv"
                ),
            )
            units_graph |= _get_whitelist_graph(
                input_case,
                file=get_abs_path(
                    "nemo_text_processing.text_normalization.lang.sv.normalizer", "data/abbreviations_nondet.tsv"
                ),
            )
            graph |= units_graph

        self.graph = graph
        self.final_graph = (self.graph @ convert_space).optimize()
        self.fst = (pynutil.insert("name: \"") + self.final_graph + pynutil.insert("\"")).optimize()
