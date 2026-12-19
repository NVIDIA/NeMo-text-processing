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
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_DIGIT_ARABIC,
    TokenFst,
    delete_double_quote,
    delete_space,
)


class FractionFst(Fraction):
    """
    Finite state transducer for verbalizing fraction
        e.g. tokens { fraction { denominator: "2" numerator: "1"} } -> 1/2
        e.g. tokens { fraction { integer_part: "1" denominator: "2" numerator: "1" } } -> 1又1/2
    """

    layout = [["integer_part", "numerator", "denominator"], ["numerator", "denominator"]]

    def __init__(self, weight: float = 0):
        super().__init__(name="fraction", weight=weight)

        integer_part = (
            pynutil.delete("integer_part:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_DIGIT_ARABIC)
            + pynutil.insert("又")
            + delete_double_quote
        )
        denominator_part = (
            pynutil.delete("denominator:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_DIGIT_ARABIC)
            + delete_double_quote
        )
        numerator_part = (
            pynutil.delete("numerator:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_DIGIT_ARABIC)
            + pynutil.insert("/")
            + delete_double_quote
        )

        graph_with_integer = (
            integer_part
            + pynini.closure(delete_space)
            + numerator_part
            + pynini.closure(delete_space)
            + denominator_part
        )
        graph_no_integer = numerator_part + pynini.closure(delete_space) + denominator_part

        final_graph = graph_with_integer | graph_no_integer

        delete_tokens = self.delete_tokens(final_graph)
        self.fst = delete_tokens.optimize()
