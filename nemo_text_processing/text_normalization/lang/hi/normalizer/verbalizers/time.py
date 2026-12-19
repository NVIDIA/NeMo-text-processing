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

from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_NOT_QUOTE,
    TokenFst,
    delete_double_quote,
    delete_space,
    insert_space,
)
from nemo_text_processing.text_normalization.base import Time


class TimeFst(Time):
    """
    Finite state transducer for verbalizing time, e.g.
        time { hours: "बारह"  minutes: "दस"  seconds: "दस" } -> बारह बजकर दस मिनट दस सेकंड
        time { hours: "सात" minutes: "चालीस"" } -> सात बजकर चालीस मिनट
        time { hours: "दस" } -> दस बजे

    Args:
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        cardinal: CardinalFst
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [["hours"], ["hours", "minutes"], ["hours", "minutes", "seconds"], ["morphosyntactic_features"]]

    def __init__(self, cardinal: TokenFst, deterministic: bool = True, weight: float = 0):
        super().__init__(name="time", deterministic=deterministic, weight=weight)

        hour = pynutil.delete("hours: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote + insert_space

        minute = pynutil.delete("minutes: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote + insert_space

        second = pynutil.delete("seconds: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote + insert_space

        insert_minute = pynutil.insert("मिनट")
        insert_second = pynutil.insert("सेकंड")
        insert_bajkar = pynutil.insert("बजकर")
        insert_baje = pynutil.insert("बजे")

        # hour minute second
        graph_hms = (
            hour
            + pynini.closure(delete_space)
            + insert_bajkar
            + insert_space
            + minute
            + pynini.closure(delete_space)
            + insert_minute
            + insert_space
            + second
            + pynini.closure(delete_space)
            + insert_second
        )

        graph_quarter = (
            pynutil.delete("morphosyntactic_features: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        )

        # hour minute
        graph_hm = (
            hour
            + pynini.closure(delete_space)
            + insert_bajkar
            + insert_space
            + minute
            + pynini.closure(delete_space)
            + insert_minute
        )

        # hour
        graph_h = hour + pynini.closure(delete_space) + insert_baje

        self.graph = graph_hms | graph_hm | graph_h | graph_quarter

        final_graph = self.graph

        delete_tokens = self.delete_tokens(final_graph)
        self.fst = delete_tokens.optimize()
