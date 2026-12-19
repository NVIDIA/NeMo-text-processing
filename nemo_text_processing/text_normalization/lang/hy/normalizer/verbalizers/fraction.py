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
    NEMO_NOT_QUOTE,
    NEMO_SIGMA,
    TokenFst,
    delete_double_quote,
    delete_space,
    insert_space,
)
from nemo_text_processing.text_normalization.base import Fraction


class FractionFst(Fraction):
    """
    Finite state transducer for verbalizing fraction
        e.g. fraction { numerator: "երկու" denominator: "երրորդ" } } -> 2/3

    """

    layout = [["numerator", "denominator"]]

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="fraction", deterministic=deterministic, weight=weight)
        numerator = pynutil.delete("numerator: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote

        denominator = (
            insert_space + pynutil.delete("denominator: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        )

        suffix = pynini.cdrewrite(pynini.cross("ըերորդ", "ներորդ"), "", "[EOS]", NEMO_SIGMA).optimize()

        graph = (numerator + pynini.closure(delete_space) + pynini.compose(denominator, suffix)).optimize()
        self.numbers = graph.optimize()
        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
