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

from typing import List

import pynini
from pynini.lib import pynutil

from nemo_text_processing.text_normalization.base import Whitelist
from nemo_text_processing.text_normalization.base.graph_utils import TokenFst, convert_space, get_abs_path, load_labels


class WhiteListFst(Whitelist):
    """
    Finite state transducer for classifying whitelist, e.g.
        "Mr." -> tokens { name: "mister" }
    Whitelisted tokens are loaded from the tsv files of module.

    Args:
        module: full Python import path of the package the files are relative to,
            e.g. nemo_text_processing.text_normalization.lang.de.normalizer
        files: tsv files of whitelist replacements, relative to module
        alternative_files: tsv files added only when deterministic is False, relative to module
        input_case: accepting either "lower_cased" or "cased" input.
        deterministic: if True will provide a single transduction option,
            for False multiple options (used for audio-based normalization); for cased input these include the
            lower-cased whitelist
        input_file: path to a file with whitelist replacements, which replaces the whitelist if deterministic, else is
            added to it
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [["name"]]

    def __init__(
        self,
        module: str,
        files: List[str],
        alternative_files: List[str] = [],
        input_case: str = "cased",
        deterministic: bool = True,
        input_file: str = None,
        weight: float = 0,
    ):
        super().__init__(name="whitelist", deterministic=deterministic, weight=weight)

        def _get_whitelist_graph(input_case, files):
            whitelist = [row for file in files for row in load_labels(file)]
            if input_case == "lower_cased":
                whitelist = [[x[0].lower()] + x[1:] for x in whitelist]
            return pynini.string_map(whitelist)

        paths = [get_abs_path(module, file) for file in files]
        graph = _get_whitelist_graph(input_case, paths)
        if not deterministic and input_case != "lower_cased":
            graph |= pynutil.add_weight(_get_whitelist_graph("lower_cased", paths), weight=0.0001)

        if input_file:
            whitelist_provided = _get_whitelist_graph(input_case, [input_file])
            if not deterministic:
                graph |= whitelist_provided
            else:
                graph = whitelist_provided

        if not deterministic and alternative_files:
            graph |= _get_whitelist_graph(input_case, [get_abs_path(module, file) for file in alternative_files])

        self.graph = graph
        self.final_graph = (self.graph @ convert_space).optimize()
        self.fst = (pynutil.insert("name: \"") + self.final_graph + pynutil.insert("\"")).optimize()
