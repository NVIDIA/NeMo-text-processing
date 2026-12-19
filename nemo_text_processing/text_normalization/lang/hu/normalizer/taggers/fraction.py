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

from nemo_text_processing.text_normalization.base import Fraction
from nemo_text_processing.text_normalization.base.graph_utils import TokenFst, get_abs_path

fraction_symbols = pynini.string_file(
    get_abs_path("nemo_text_processing.text_normalization.lang.hu.normalizer", "data/fractions/fraction_symbols.tsv")
)


class FractionFst(Fraction):
    """
    Finite state transducer for classifying fraction
    "23 4/6" ->
    fraction { integer: "huszonhárom" numerator: "négy" denominator: "hatod" preserve_order: true }

    Args:
        cardinal: cardinal TokenFst
        ordinal: ordinal TokenFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["integer_part", "numerator", "denominator", "preserve_order"],
        ["negative", "integer_part", "numerator", "denominator", "preserve_order"],
        ["negative", "numerator", "denominator", "preserve_order"],
        ["numerator", "denominator", "preserve_order"],
    ]

    def __init__(self, cardinal, ordinal, deterministic: bool = True, weight: float = 0):
        super().__init__(name="fraction", deterministic=deterministic, weight=weight)
        cardinal_graph = cardinal.graph

        self.optional_graph_negative = pynini.closure(
            pynutil.insert("negative: ") + pynini.cross("-", "\"true\" "), 0, 1
        )
        self.integer = pynutil.insert("integer_part: \"") + cardinal_graph + pynutil.insert("\"")
        self.numerator = (
            pynutil.insert("numerator: \"") + cardinal_graph + pynini.cross(pynini.union("/", " / "), "\" ")
        )
        self.denominator = pynutil.insert("denominator: \"") + ordinal.fractional + pynutil.insert("\"")

        fraction = (fraction_symbols @ (self.numerator + self.denominator)) | (self.numerator + self.denominator)

        self.graph = self.optional_graph_negative + pynini.closure(self.integer + pynini.accep(" "), 0, 1) + fraction

        graph = self.graph + pynutil.insert(" preserve_order: true")
        final_graph = self.add_tokens(graph)
        self.fst = final_graph.optimize()
