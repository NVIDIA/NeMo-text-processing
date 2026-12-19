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
    TokenFst,
    delete_double_quote,
    delete_space,
)
from nemo_text_processing.text_normalization.base import Time


class TimeFst(Time):
    """
    Finite state transducer for verbalizing time
        e.g. time { hours: "02:15" } -> "02:15"
    """

    layout = [["hours"], ["hours", "minutes"]]

    def __init__(self, weight: float = 0):
        super().__init__(name="time", weight=weight)
        hour = (
            pynutil.delete("hours: ") + delete_double_quote + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        )
        minutes = (
            pynutil.delete("minutes: ") + delete_double_quote + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        )

        graph_preserve_order = pynutil.delete("hours: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote

        # for cases that require permutations for the correct verbalization
        graph_reverse_order = (
            hour + pynini.closure(delete_space) + pynutil.insert(":") + minutes + pynini.closure(delete_space)
        )

        graph = graph_preserve_order | graph_reverse_order
        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
