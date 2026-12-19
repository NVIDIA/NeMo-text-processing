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

from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_DIGIT_ARABIC,
    NEMO_NOT_QUOTE,
    TokenFst,
    delete_double_quote,
    delete_space,
    get_abs_path,
)
from nemo_text_processing.text_normalization.base import Ordinal


class OrdinalFst(Ordinal):
    """
    Finite state transducer for verbalizing ordinal, e.g.
        ordinal { integer: "13" morphosyntactic_features: "e" } -> 13ᵉ

    Given 'special' terms for ordinals (e.g. siècle), renders
        amount in conventional format. e.g.

        ordinal { integer: "13" morphosyntactic_features: "e/siècle" } -> XIIIᵉ
    """

    layout = [["integer", "morphosyntactic_features"]]

    def __init__(self, weight: float = 0):
        super().__init__(name="ordinal", weight=weight)
        graph_integer = (
            pynutil.delete("integer:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )

        replace_suffix = pynini.union(
            pynini.cross("e", "ᵉ"),  # only delete first quote since there may be more features
            pynini.cross("d", "ᵈ"),
            pynini.cross("r", "ʳ"),
            pynini.cross("s", "ˢ"),
        )
        replace_suffix = pynutil.delete(" morphosyntactic_features: \"") + replace_suffix.plus

        graph_arabic = graph_integer + replace_suffix.plus

        # For roman.
        graph_roman_digits = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.fr.inverse_normalizer", "data/roman/digits_large.tsv"
            )
        ).invert()
        graph_roman_ties = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.fr.inverse_normalizer", "data/roman/ties_large.tsv"
            )
        ).invert()
        graph_roman_hundreds = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.fr.inverse_normalizer", "data/roman/hundreds_large.tsv"
            )
        ).invert()
        graph_roman_zero_digit = pynutil.delete("0")

        graph_roman_hundreds = NEMO_DIGIT_ARABIC**3 @ (
            graph_roman_hundreds
            + pynini.union(graph_roman_ties, graph_roman_zero_digit)
            + pynini.union(graph_roman_digits, graph_roman_zero_digit)
        )
        graph_roman_ties = NEMO_DIGIT_ARABIC**2 @ (
            graph_roman_ties + pynini.union(graph_roman_digits, graph_roman_zero_digit)
        )
        graph_roman_digits = NEMO_DIGIT_ARABIC @ graph_roman_digits

        graph_roman_integers = graph_roman_hundreds | graph_roman_ties | graph_roman_digits

        graph_roman = (graph_integer @ graph_roman_integers) + replace_suffix
        graph_roman += pynini.cross("/", " ") + "siècle"

        graph = (graph_roman | graph_arabic) + delete_double_quote

        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
