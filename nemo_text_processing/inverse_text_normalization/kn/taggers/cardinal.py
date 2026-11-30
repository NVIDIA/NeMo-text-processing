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

from nemo_text_processing.inverse_text_normalization.kn.graph_utils import (
    INPUT_CASED,
    INPUT_LOWER_CASED,
    MINUS,
    NEMO_KN_DIGIT,
    NEMO_SPACE,
    GraphFst,
    delete_space,
)
from nemo_text_processing.inverse_text_normalization.kn.utils import get_abs_path


def _load_inverted_tsv(rel_path: str) -> pynini.FstLike:
    return pynini.string_file(get_abs_path(rel_path)).invert()


class CardinalFst(GraphFst):
    """
    Finite state transducer for classifying Kannada cardinals in ITN, e.g.
       "ಋಣ ನೂರ ಇಪ್ಪತ್ತ್ಮೂರು" -> cardinal { negative: "-" integer: "೧೨೩" }
    """

    def __init__(self, input_case: str = INPUT_LOWER_CASED):
        super().__init__(name="cardinal", kind="classify")
        self.input_case = input_case

        graph_zero = _load_inverted_tsv("data/numbers/zero.tsv")
        graph_digit = _load_inverted_tsv("data/numbers/digit.tsv")
        graph_teens_and_ties = _load_inverted_tsv("data/numbers/teens_and_ties.tsv")
        graph_additional = _load_inverted_tsv("data/numbers/additional_numbers.tsv")
        graph_fractions = _load_inverted_tsv("data/numbers/fractions.tsv")
        graph_fraction_idioms = _load_inverted_tsv("data/numbers/fraction_idioms.tsv")
        graph_hundred_variants = _load_inverted_tsv("data/numbers/hundred_variants.tsv")

        scale_markers = _load_inverted_tsv("data/numbers/scale_markers.tsv")
        scale_standalone = _load_inverted_tsv("data/numbers/scale_standalone.tsv")

        self.graph_zero = graph_zero
        self.graph_digit = graph_digit
        self.graph_teens_and_ties = graph_teens_and_ties

        self.graph_two_digit = (
            graph_teens_and_ties | graph_additional | (pynutil.insert("೦") + graph_digit)
        ).optimize()
        self.graph_digit_or_pair = (self.graph_two_digit | graph_digit).optimize()

        optional_space = pynini.closure(delete_space, 0, 1)

        def marker_for(key: str) -> pynini.FstLike:
            marker_words = pynini.project(pynini.compose(scale_markers, key), "input")
            return pynutil.delete(marker_words)

        def build_hundred_graph() -> pynini.FstLike:
            hundred_marker = marker_for("hundred")
            hundred_prefix = (self.graph_digit_or_pair | pynutil.insert("೧")) + delete_space + hundred_marker
            return pynini.union(
                hundred_prefix + optional_space + (self.graph_two_digit | pynutil.insert("೦೦")),
                graph_hundred_variants + optional_space + self.graph_two_digit,
                graph_hundred_variants,
                pynutil.insert("೦") + self.graph_two_digit,
                pynutil.insert("೦೦೦"),
            ).optimize()

        def build_scale_slot(marker_key: str, default_weight: float = 0.1) -> pynini.FstLike:
            marker = marker_for(marker_key)
            return pynini.union(
                self.graph_digit_or_pair + delete_space + marker,
                pynutil.insert("೦೦", weight=default_weight),
            ).optimize()

        graph_hundred_component = build_hundred_graph()
        graph_in_thousands = build_scale_slot("thousand")
        graph_in_lakhs = build_scale_slot("lakh")
        graph_in_crores = build_scale_slot("crore")

        graph_ind = (
            graph_in_crores
            + optional_space
            + graph_in_lakhs
            + optional_space
            + graph_in_thousands
            + optional_space
            + graph_hundred_component
        ).optimize()

        graph_no_prefix = pynutil.add_weight(scale_standalone, 2.0)
        graph_raw_digits = pynini.closure(NEMO_KN_DIGIT, 1)

        scaled_fractions = pynutil.add_weight(graph_fractions + pynutil.insert("೦"), 0.5)

        core_number_graph = pynini.union(
            graph_ind,
            graph_zero,
            graph_no_prefix,
            graph_fraction_idioms,
            scaled_fractions,
            pynutil.add_weight(self.graph_digit_or_pair, 1.5),
            pynutil.add_weight(graph_fractions, 1.5),
            pynutil.add_weight(graph_raw_digits, 20.0),
        )

        strip_leading_zeros = pynini.union(
            pynutil.delete(pynini.closure("೦"))
            + pynini.difference(NEMO_KN_DIGIT, "೦")
            + pynini.closure(NEMO_KN_DIGIT),
            "೦",
        )
        core_number_graph = (core_number_graph @ strip_leading_zeros).optimize()

        labels_exception = [pynini.string_file(get_abs_path("data/numbers/labels_exception.tsv"))]
        graph_exception = pynini.union(*labels_exception).optimize()

        self.graph_no_exception = core_number_graph
        self.graph = (
            (pynini.project(core_number_graph, "input") - graph_exception.arcsort()) @ core_number_graph
        ).optimize()

        optional_minus_graph = pynini.closure(
            pynutil.insert("negative: ") + pynini.cross(MINUS, "\"-\"") + NEMO_SPACE, 0, 1
        )

        final_graph = optional_minus_graph + pynutil.insert("integer: \"") + self.graph + pynutil.insert("\"")
        self.fst = self.add_tokens(final_graph).optimize()
