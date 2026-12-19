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

from nemo_text_processing.text_normalization.base import Ordinal
from nemo_text_processing.text_normalization.base.graph_utils import (
    INPUT_CASED,
    INPUT_LOWER_CASED,
    NEMO_SIGMA,
    TokenFst,
    capitalized_input_graph,
    delete_space,
    get_abs_path,
)


class OrdinalFst(Ordinal):
    """
    Finite state transducer for classifying ordinal
        vigésimo primero -> ordinal { integer: "21" morphosyntactic_features: "o" }
    This class converts ordinal up to "millesímo" (one thousandth) exclusive.

    Cardinals below ten are not converted (in order to avoid
    e.g. "primero hice ..." -> "1.º hice...", "segunda guerra mundial" -> "2.ª guerra mundial"
    and any other odd conversions.)

    This FST also records the ending of the ordinal (called "morphosyntactic_features"):
    either "o", "a", or "er".

    Args:
        cardinal: CardinalFst
        input_case: accepting either "lower_cased" or "cased" input.
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [["integer", "morphosyntactic_features"]]

    def __init__(self, cardinal: TokenFst, input_case: str = INPUT_LOWER_CASED, weight: float = 0):
        super().__init__(name="ordinal", weight=weight)

        cardinal_graph = cardinal.graph_no_exception
        graph_digit = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.es.inverse_normalizer", "data/ordinals/digit.tsv"
            )
        )
        graph_teens = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.es.inverse_normalizer", "data/ordinals/teen.tsv"
            )
        )
        graph_twenties = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.es.inverse_normalizer", "data/ordinals/twenties.tsv"
            )
        )
        graph_ties = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.es.inverse_normalizer", "data/ordinals/ties.tsv"
            )
        )
        graph_hundreds = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.es.inverse_normalizer", "data/ordinals/hundreds.tsv"
            )
        )

        if input_case == INPUT_CASED:
            graph_digit |= pynini.string_file(
                get_abs_path(
                    "nemo_text_processing.text_normalization.lang.es.inverse_normalizer",
                    "data/ordinals/digit_capitalized.tsv",
                )
            ).optimize()
            graph_teens |= pynini.string_file(
                get_abs_path(
                    "nemo_text_processing.text_normalization.lang.es.inverse_normalizer",
                    "data/ordinals/teen_capitalized.tsv",
                )
            ).optimize()
            graph_twenties |= pynini.string_file(
                get_abs_path(
                    "nemo_text_processing.text_normalization.lang.es.inverse_normalizer",
                    "data/ordinals/twenties_capitalized.tsv",
                )
            ).optimize()
            graph_ties |= pynini.string_file(
                get_abs_path(
                    "nemo_text_processing.text_normalization.lang.es.inverse_normalizer",
                    "data/ordinals/ties_capitalized.tsv",
                )
            ).optimize()
            graph_hundreds |= pynini.string_file(
                get_abs_path(
                    "nemo_text_processing.text_normalization.lang.es.inverse_normalizer",
                    "data/ordinals/hundreds_capitalized.tsv",
                )
            ).optimize()

        full_graph_ties = graph_ties | (graph_ties + pynini.cross(" ", "y") + graph_digit)

        ordinal_graph_union = pynini.union(
            graph_digit,
            graph_teens,
            graph_twenties,
            full_graph_ties,
            graph_hundreds,
        )

        accept_o_endings = NEMO_SIGMA + pynini.accep("o")
        accept_a_endings = NEMO_SIGMA + pynini.accep("a")
        accept_er_endings = NEMO_SIGMA.closure() + pynini.accep("er")

        ordinal_graph_o = accept_o_endings @ ordinal_graph_union
        ordinal_graph_a = accept_a_endings @ ordinal_graph_union
        ordinal_graph_er = accept_er_endings @ ordinal_graph_union

        # 'optional_numbers_in_front' have negative weight so we always
        # include them if they're there
        optional_numbers_in_front = (
            pynutil.add_weight(ordinal_graph_union, -0.1) + pynini.closure(delete_space).closure()
        ).closure()
        graph_o_suffix = (optional_numbers_in_front + ordinal_graph_o) @ cardinal_graph
        graph_a_suffix = (optional_numbers_in_front + ordinal_graph_a) @ cardinal_graph
        graph_er_suffix = (optional_numbers_in_front + ordinal_graph_er) @ cardinal_graph

        self.graph_masc_num_no_exception = graph_o_suffix.optimize()

        # don't convert ordinals from one to nine inclusive
        graph_exception = pynini.project(pynini.union(graph_digit), 'input')
        graph_o_suffix = (pynini.project(graph_o_suffix, "input") - graph_exception.arcsort()) @ graph_o_suffix
        graph_a_suffix = (pynini.project(graph_a_suffix, "input") - graph_exception.arcsort()) @ graph_a_suffix
        graph_er_suffix = (pynini.project(graph_er_suffix, "input") - graph_exception.arcsort()) @ graph_er_suffix

        if input_case == INPUT_CASED:
            graph_o_suffix = capitalized_input_graph(graph_o_suffix)
            graph_a_suffix = capitalized_input_graph(graph_a_suffix)
            graph_er_suffix = capitalized_input_graph(graph_er_suffix)

        graph = (
            pynutil.insert("integer: \"")
            + graph_o_suffix
            + pynutil.insert("\"")
            + pynutil.insert(" morphosyntactic_features: \"o\"")
        )
        graph |= (
            pynutil.insert("integer: \"")
            + graph_a_suffix
            + pynutil.insert("\"")
            + pynutil.insert(" morphosyntactic_features: \"a\"")
        )
        graph |= (
            pynutil.insert("integer: \"")
            + graph_er_suffix
            + pynutil.insert("\"")
            + pynutil.insert(" morphosyntactic_features: \"er\"")
        )

        final_graph = self.add_tokens(graph)
        self.fst = final_graph.optimize()
