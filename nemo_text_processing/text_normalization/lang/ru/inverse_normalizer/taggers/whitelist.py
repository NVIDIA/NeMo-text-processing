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
from nemo_text_processing.text_normalization.base.graph_utils import TokenFst, convert_space, get_abs_path


class WhiteListFst(Whitelist):
    """
    Finite state transducer for classifying whitelist, e.g.
        "квартира" -> telephone { number_part: "кв." }

    Args:
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        input_file: path to a file with whitelist replacements (each line of the file: written_form\tspoken_form\n),
            e.g. nemo_text_processing/text_normalization/lang/en/inverse_normalizer/data/whitelist.tsv
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [["name"]]

    def __init__(self, deterministic: bool = True, input_file: str = None, weight: float = 0):
        super().__init__(name="whitelist", deterministic=deterministic, weight=weight)

        if input_file:
            whitelist = pynini.string_file(input_file).invert()
        else:
            whitelist = pynini.string_file(
                get_abs_path("nemo_text_processing.text_normalization.lang.ru.normalizer", "data/whitelist.tsv")
            ).invert()
        graph = pynutil.insert("name: \"") + (whitelist @ convert_space) + pynutil.insert("\"")
        self.fst = graph.optimize()
