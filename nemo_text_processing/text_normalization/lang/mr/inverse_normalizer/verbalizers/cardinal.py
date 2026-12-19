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
    TokenFst,
    delete_double_quote,
    delete_space,
)


class CardinalFst(Cardinal):
    """
    Finite state transducer for verbalizing cardinal
        e.g. cardinal { negative: "-" integer: "३३६२००" } : -३३६२००
    """

    layout = [["integer"], ["negative", "integer"]]

    def __init__(self, weight: float = 0):
        super().__init__(name="cardinal", weight=weight)

        optional_sign = pynini.closure(
            pynutil.delete("negative:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.accep("-")
            + delete_double_quote
            + pynini.closure(delete_space),
            0,
            1,
        )
        graph = (
            pynutil.delete("integer:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(
                NEMO_DIGIT_DEVANAGARI, 1
            )  # Accepts at least one digit change nemo digit to whatever is relevant
            + delete_double_quote
            + pynini.closure(delete_space)
        )
        # graph = optional_sign + graph # concatenates two properties
        graph = optional_sign + graph
        delete_tokens = self.delete_tokens(graph)  # removes semiotic class tag

        self.fst = delete_tokens.optimize()
