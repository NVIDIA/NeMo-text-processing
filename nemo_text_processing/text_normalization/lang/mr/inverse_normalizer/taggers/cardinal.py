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

from nemo_text_processing.text_normalization.base import Cardinal
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_DIGIT_DEVANAGARI,
    NEMO_SPACE,
    TokenFst,
    delete_space,
    get_abs_path,
)
from nemo_text_processing.text_normalization.lang.mr.graph_utils import MINUS


class CardinalFst(Cardinal):
    """
    Finite state transducer for classifying cardinals
        e.g. तेहतीस -> cardinal { integer: "३३" }
    """

    layout = [["integer"], ["negative", "integer"]]

    def __init__(self, weight: float = 0):
        super().__init__(name="cardinal", weight=weight)
        graph_zero = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.mr.inverse_normalizer", "data/numbers/zero.tsv")
        ).invert()
        graph_digits = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.mr.inverse_normalizer", "data/numbers/digits.tsv"
            )
        ).invert()
        graph_tens = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.mr.inverse_normalizer", "data/numbers/tens.tsv")
        ).invert()
        graph_hundred_unique = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.mr.inverse_normalizer", "data/numbers/hundred.tsv"
            )
        ).invert()

        graph_hundred = pynini.cross("शे", "")

        graph_hundred_component = pynini.union(graph_digits + graph_hundred, pynutil.insert("०"))
        graph_hundred_component += pynini.closure(delete_space)
        graph_hundred_component += pynini.union(pynutil.insert("००"), graph_tens, pynutil.insert("०") + graph_digits)

        graph_hundred_component_at_least_one_non_zero_digit = graph_hundred_component @ (
            pynini.closure(NEMO_DIGIT_DEVANAGARI)
            + (NEMO_DIGIT_DEVANAGARI - "०")
            + pynini.closure(NEMO_DIGIT_DEVANAGARI)
        )
        self.graph_hundred_component_at_least_one_non_zero_digit = graph_hundred_component_at_least_one_non_zero_digit

        # eleven hundred -> 1100 etc form
        graph_hundred_as_thousand = graph_tens + graph_hundred
        graph_hundred_as_thousand += pynini.closure(delete_space) + pynini.union(
            pynutil.insert("००"), graph_tens, pynutil.insert("०") + graph_digits
        )

        graph_hundreds = graph_hundred_component | graph_hundred_as_thousand

        graph_two_digit_component = pynini.union(pynutil.insert("००"), graph_tens, pynutil.insert("०") + graph_digits)

        graph_two_digit_component_at_least_one_non_zero_digit = graph_two_digit_component @ (
            pynini.closure(NEMO_DIGIT_DEVANAGARI)
            + (NEMO_DIGIT_DEVANAGARI - "०")
            + pynini.closure(NEMO_DIGIT_DEVANAGARI)
        )
        self.graph_two_digit_component_at_least_one_non_zero_digit = (
            graph_two_digit_component_at_least_one_non_zero_digit
        )

        graph_thousands = pynini.union(
            graph_two_digit_component_at_least_one_non_zero_digit
            + pynini.closure(delete_space)
            + pynutil.delete("हजार"),
            pynutil.insert("००", weight=0.1),
        )

        graph_lakhs = pynini.union(
            graph_two_digit_component_at_least_one_non_zero_digit
            + pynini.closure(delete_space)
            + pynutil.delete("लाख"),
            pynutil.insert("००", weight=0.1),
        )

        graph_crores = pynini.union(
            graph_two_digit_component_at_least_one_non_zero_digit
            + pynini.closure(delete_space)
            + pynutil.delete("कोटी"),
            pynutil.insert("००", weight=0.1),
        )

        graph_arabs = pynini.union(
            graph_two_digit_component_at_least_one_non_zero_digit
            + pynini.closure(delete_space)
            + pynutil.delete("अब्ज"),
            pynutil.insert("००", weight=0.1),
        )

        graph_higher_powers = (
            graph_arabs
            + pynini.closure(delete_space)
            + graph_crores
            + pynini.closure(delete_space)
            + graph_lakhs
            + pynini.closure(delete_space)
            + graph_thousands
        )

        graph = pynini.union(
            graph_higher_powers + pynini.closure(delete_space) + graph_hundreds,
            graph_hundred_unique,
            graph_zero,
        )

        graph = graph @ pynini.union(
            pynutil.delete(pynini.closure("०"))
            + pynini.difference(NEMO_DIGIT_DEVANAGARI, "०")
            + pynini.closure(NEMO_DIGIT_DEVANAGARI),
            "०",
        )
        graph = graph.optimize()

        self.graph = (pynini.project(graph, "input")) @ graph

        optional_minus_graph = pynini.closure(
            pynutil.insert("negative: ") + pynini.cross(MINUS, "\"-\"") + NEMO_SPACE, 0, 1
        )

        final_graph = optional_minus_graph + pynutil.insert("integer: \"") + graph + pynutil.insert("\"")
        final_graph = self.add_tokens(final_graph)
        self.fst = final_graph.optimize()
