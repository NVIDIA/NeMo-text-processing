# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# Copyright 2024 and onwards Google, Inc.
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

from nemo_text_processing.text_normalization.base import Time
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_CHAR,
    TokenFst,
    delete_double_quote,
    delete_space,
    insert_space,
)
from nemo_text_processing.text_normalization.lang.hi.graph_utils import NEMO_DIGIT_DEVANAGARI


class TimeFst(Time):
    """
    Finite state transducer for verbalizing time, e.g.
        e.g. एक बजके सात मिनट -> time { hours: "१" minutes: "७" }
        e.g. चार बजे चवालीस मिनट -> time { hours: "४" minutes: "४४" }
    """

    layout = [
        ["hours"],
        ["hours", "minutes"],
        ["hours", "minutes", "seconds"],
        ["hours", "seconds"],
        ["minutes", "seconds"],
    ]

    def __init__(self, weight: float = 0):
        super().__init__(name="time", weight=weight)
        hour = (
            pynutil.delete("hours:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_DIGIT_DEVANAGARI, 1)
            + delete_double_quote
        )
        minute = (
            pynutil.delete("minutes:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_DIGIT_DEVANAGARI, 1)
            + delete_double_quote
        )
        second = (
            pynutil.delete("seconds:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_DIGIT_DEVANAGARI, 1)
            + delete_double_quote
        )

        graph_hour = (
            hour
            + pynini.closure(delete_space)
            + pynutil.insert(":")
            + pynini.closure(delete_space)
            + pynutil.insert("००")
            + pynini.closure(delete_space)
        )

        # hour minute second
        graph_hms = (
            hour
            + pynini.closure(delete_space)
            + pynutil.insert(":")
            + pynini.closure(delete_space)
            + minute
            + pynini.closure(delete_space)
            + pynutil.insert(":")
            + pynini.closure(delete_space)
            + second
            + pynini.closure(delete_space)
        )

        # hour minute
        graph_hm = (
            hour
            + pynini.closure(delete_space)
            + pynutil.insert(":")
            + pynini.closure(delete_space)
            + minute
            + pynini.closure(delete_space)
        )

        # hour second
        graph_hs = (
            hour
            + pynini.closure(delete_space)
            + pynutil.insert(":")
            + pynini.closure(delete_space)
            + pynutil.insert("००")
            + pynini.closure(delete_space)
            + pynutil.insert(":")
            + second
            + pynini.closure(delete_space)
        )

        # minute second
        graph_ms = (
            pynutil.insert("००")
            + pynini.closure(delete_space)
            + pynutil.insert(":")
            + pynini.closure(delete_space)
            + minute
            + pynini.closure(delete_space)
            + pynutil.insert(":")
            + pynini.closure(delete_space)
            + second
            + pynini.closure(delete_space)
        )

        graph = graph_hour | graph_hms | graph_hm | graph_hs | graph_ms

        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
