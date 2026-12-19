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

from nemo_text_processing.text_normalization.base import Cardinal
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_DIGIT_ARABIC,
    NEMO_NOT_QUOTE,
    TokenFst,
    delete_double_quote,
    delete_space,
)


class CardinalFst(Cardinal):
    """
    Finite state transducer for verbalizing cardinals, e.g.
    cardinal { integer: "23" } -> 23
    cardinal { negative: "-" integer: "23" } -> -23
    cardinal { positive: "+" integer: "23" } -> +23
    """

    layout = [["integer"], ["negative", "integer"]]

    def __init__(self, weight: float = 0):
        super().__init__(name="cardinal", weight=weight)

        optional_sign = (
            pynutil.delete("negative:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE)
            + delete_double_quote
            + pynini.closure(delete_space)
        )

        graph = (
            pynutil.delete("integer:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )

        exactly_three_digits = NEMO_DIGIT_ARABIC**3
        at_most_three_digits = pynini.closure(NEMO_DIGIT_ARABIC, 1, 3)

        group_by_threes = at_most_three_digits + (pynutil.insert(",") + exactly_three_digits).closure()
        graph = graph @ group_by_threes

        final_graph = pynini.closure(optional_sign, 0, 1) + graph

        final_graph = self.delete_tokens(final_graph)
        self.fst = final_graph.optimize()
