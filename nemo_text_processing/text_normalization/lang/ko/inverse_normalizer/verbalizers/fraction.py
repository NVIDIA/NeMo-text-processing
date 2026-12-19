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

from nemo_text_processing.text_normalization.base import Fraction
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_NON_BREAKING_SPACE,
    NEMO_NOT_QUOTE,
    NEMO_SPACE,
    TokenFst,
    delete_double_quote,
    insert_space,
)


class FractionFst(Fraction):

    layout = [
        ["integer_part", "numerator", "denominator"],
        ["integer_part", "numerator", "denominator", "suffix"],
        ["negative", "integer_part", "numerator", "denominator"],
        ["negative", "integer_part", "numerator", "denominator", "suffix"],
        ["negative", "numerator", "denominator"],
        ["negative", "numerator", "denominator", "suffix"],
        ["numerator", "denominator"],
        ["numerator", "denominator", "suffix"],
    ]

    def __init__(self, weight: float = 0):
        """
        Fitite state transducer for classifying fractions
        e.g.,
        fraction { denominator: "사" numerator: "삼" } -> 3/4
        fraction { integer_part: "일" denominator: "사" numerator: "삼" } -> 1 3/4
        fraction { denominator: "루트삼" numerator: "일" } -> 1/√3
        fraction { denominator: "일점육오" numerator: "오십" } -> 50/1.65
        fraction { denominator: "이루트육" numerator: "삼" } -> 3/2√6
        """
        super().__init__(name="fraction", weight=weight)

        sign_component = pynutil.delete("negative: \"") + pynini.closure("-", 1) + delete_double_quote

        mixed_number_component = (
            pynutil.delete("integer_part: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        )

        denominator_component = (
            pynutil.delete("denominator: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        )

        numerator_component = pynutil.delete("numerator: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote

        suffix_component = (
            pynini.closure(pynutil.delete(NEMO_SPACE), 0, 1)
            + pynutil.delete('suffix: "')
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )
        optional_suffix = pynini.closure(insert_space + suffix_component, 0, 1)

        regular_graph = (
            pynini.closure((sign_component + pynutil.delete(NEMO_SPACE)), 0, 1)
            + pynini.closure(
                mixed_number_component + pynutil.delete(NEMO_SPACE) + pynutil.insert(NEMO_NON_BREAKING_SPACE)
            )
            + numerator_component
            + pynutil.delete(NEMO_SPACE)
            + pynutil.insert("/")
            + denominator_component
            + optional_suffix
        )

        final_graph = self.delete_tokens(regular_graph)

        self.fst = final_graph.optimize()
