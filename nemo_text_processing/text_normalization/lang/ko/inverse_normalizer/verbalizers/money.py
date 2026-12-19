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

from nemo_text_processing.text_normalization.base import Money
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_CHAR,
    NEMO_SPACE,
    TokenFst,
    delete_double_quote,
    delete_space,
)


class MoneyFst(Money):
    """
    Finite state transducer for classifying money
        e.g. 오만 삼천원 -> money { integer_part: "53000" currency: "원" }

    Args:
        weight: the grammar's weight in a UnionFst's union
    """

    def __init__(self, weight: float = 0):
        super().__init__(name="money", weight=weight)
        integer = (
            pynutil.delete("integer_part:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_CHAR - NEMO_SPACE, 1)
            + delete_double_quote
        )

        unit = (
            pynutil.delete("currency:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_CHAR - NEMO_SPACE, 1)
            + delete_double_quote
        )

        optional_space = pynini.closure(pynutil.delete(NEMO_SPACE), 0, 1).optimize()

        graph = unit + optional_space + integer
        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
