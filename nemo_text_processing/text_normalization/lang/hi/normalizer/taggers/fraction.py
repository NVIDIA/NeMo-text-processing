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
from nemo_text_processing.text_normalization.base.graph_utils import NEMO_SPACE, TokenFst, get_abs_path, insert_space
from nemo_text_processing.text_normalization.lang.hi.graph_utils import HI_DEDH, HI_DHAI, HI_PAUNE, HI_SADHE, HI_SAVVA

HI_ONE_HALF = "१/२"
HI_ONE_QUARTER = "१/४"
HI_THREE_QUARTERS = "३/४"


class FractionFst(Fraction):
    """
    Finite state transducer for classifying fraction
    "२३ ४/६" ->
    fraction { integer: "तेईस" numerator: "चार" denominator: "छह"}
    ४/६" ->
    fraction { numerator: "चार" denominator: "छह"}


    Args:
        cardinal: cardinal TokenFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["integer_part", "numerator", "denominator"],
        ["morphosyntactic_features"],
        ["negative", "integer_part", "numerator", "denominator"],
        ["negative", "numerator", "denominator"],
        ["numerator", "denominator"],
    ]

    def __init__(self, cardinal, deterministic: bool = True, weight: float = 0):
        super().__init__(name="fraction", deterministic=deterministic, weight=weight)

        cardinal_graph = cardinal.final_graph

        self.optional_graph_negative = pynini.closure(
            pynutil.insert("negative: ") + pynini.cross("-", "\"true\"") + insert_space, 0, 1
        )

        self.integer = pynutil.insert("integer_part: \"") + cardinal_graph + pynutil.insert("\"")

        self.numerator = (
            pynutil.insert("numerator: \"")
            + cardinal_graph
            + pynini.cross(pynini.union("/", NEMO_SPACE + "/" + NEMO_SPACE), "\"")
            + insert_space
        )

        self.denominator = pynutil.insert("denominator: \"") + cardinal_graph + pynutil.insert("\"")

        dedh_dhai_graph = pynini.string_map(
            [("१" + NEMO_SPACE + HI_ONE_HALF, HI_DEDH), ("२" + NEMO_SPACE + HI_ONE_HALF, HI_DHAI)]
        )

        savva_numbers = cardinal_graph + pynini.cross(NEMO_SPACE + HI_ONE_QUARTER, "")
        savva_graph = pynutil.insert(HI_SAVVA) + insert_space + savva_numbers

        sadhe_numbers = cardinal_graph + pynini.cross(NEMO_SPACE + HI_ONE_HALF, "")
        sadhe_graph = pynutil.insert(HI_SADHE) + insert_space + sadhe_numbers

        paune = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.hi.normalizer", "data/whitelist/paune_mappings.tsv"
            )
        )
        paune_numbers = paune + pynini.cross(NEMO_SPACE + HI_THREE_QUARTERS, "")
        paune_graph = pynutil.insert(HI_PAUNE) + insert_space + paune_numbers

        common_fraction_map = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.hi.normalizer", "data/fraction/common_fractions.tsv"
            )
        )

        graph_common_fraction = (
            pynutil.insert("morphosyntactic_features: \"") + common_fraction_map + pynutil.insert("\"") + insert_space
        )

        graph_dedh_dhai = (
            pynutil.insert("morphosyntactic_features: \"") + dedh_dhai_graph + pynutil.insert("\"") + insert_space
        )

        graph_savva = (
            pynutil.insert("morphosyntactic_features: \"") + savva_graph + pynutil.insert("\"") + insert_space
        )

        graph_sadhe = (
            pynutil.insert("morphosyntactic_features: \"") + sadhe_graph + pynutil.insert("\"") + insert_space
        )

        graph_paune = (
            pynutil.insert("morphosyntactic_features: \"") + paune_graph + pynutil.insert("\"") + insert_space
        )

        final_graph = (
            self.optional_graph_negative
            + pynini.closure(self.integer + pynini.accep(NEMO_SPACE), 0, 1)
            + self.numerator
            + self.denominator
        )

        weighted_graph = (
            final_graph
            | pynutil.add_weight(graph_common_fraction, -0.3)
            | pynutil.add_weight(graph_dedh_dhai, -0.2)
            | pynutil.add_weight(graph_paune, -0.2)
            | pynutil.add_weight(graph_savva, -0.1)
            | pynutil.add_weight(graph_sadhe, -0.1)
        )

        self.graph = weighted_graph

        graph = self.graph
        graph = self.add_tokens(graph)
        self.fst = graph.optimize()
