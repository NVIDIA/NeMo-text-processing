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

import os

import pynini
from pynini.lib import pynutil

from nemo_text_processing.text_normalization.base.graph_utils import (
    TokenFst,
    convert_space,
    get_abs_path,
    insert_space,
    string_map_cased,
)
from nemo_text_processing.text_normalization.base import Whitelist


class WhiteListFst(Whitelist):
    """
    Finite state transducer for classifying whitelisted tokens
        e.g. misses -> tokens { name: "mrs." }
    This class has highest priority among all classifier grammars.
    Whitelisted tokens are defined and loaded from "data/whitelist.tsv" (unless input_file specified).

    Args:
        input_file: path to a file with whitelist replacements (each line of the file: written_form\tspoken_form\n),
            e.g. nemo_text_processing/text_normalization/lang/he/inverse_normalizer/data/whitelist.tsv
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [["name"]]

    def __init__(self, input_file: str = None, weight: float = 0):
        super().__init__(name="whitelist", weight=weight)
        prefix_graph = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.he.inverse_normalizer", "data/prefix.tsv")
        )

        if input_file is None:
            input_file = get_abs_path(
                "nemo_text_processing.text_normalization.lang.he.inverse_normalizer", "data/whitelist.tsv"
            )

        if not os.path.exists(input_file):
            raise ValueError(f"Whitelist file {input_file} not found")

        optional_prefix_graph = pynini.closure(
            pynutil.insert('morphosyntactic_features: "') + prefix_graph + pynutil.insert('"') + insert_space,
            0,
            1,
        )
        whitelist = string_map_cased(input_file)
        graph = pynutil.insert('name: "') + (whitelist @ convert_space) + pynutil.insert('"')
        final_graph = optional_prefix_graph + graph
        self.fst = final_graph.optimize()
