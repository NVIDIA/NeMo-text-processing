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

from nemo_text_processing.text_normalization.base import Time
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_CHAR,
    NEMO_DIGIT_ARABIC,
    TokenFst,
    delete_double_quote,
    insert_space,
)
from nemo_text_processing.text_normalization.lang.vi.graph_utils import NEMO_SPACE, delete_space


class TimeFst(Time):
    """
    Finite state transducer for verbalizing time, e.g.
        time { hours: "3" } -> 3h
        time { hours: "12" minutes: "30" } -> 12:30
        time { hours: "1" minutes: "12" second: "22"} -> 1:12:22
        time { minutes: "36" second: "45"} -> 36p45s
        time { hours: "2" zone: "gmt" } -> 2h gmt
    """

    def __init__(self, weight: float = 0):
        super().__init__(name="time", weight=weight)
        add_leading_zero_to_double_digit = pynini.union(
            NEMO_DIGIT_ARABIC + NEMO_DIGIT_ARABIC, pynutil.insert("0") + NEMO_DIGIT_ARABIC
        )
        hour = (
            pynutil.delete("hours:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_DIGIT_ARABIC, 1)
            + delete_double_quote
        )
        minute = (
            pynutil.delete("minutes:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_DIGIT_ARABIC, 1)
            + delete_double_quote
        )
        second = (
            pynutil.delete("seconds:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_DIGIT_ARABIC, 1)
            + delete_double_quote
        )
        zone = (
            pynini.closure(delete_space)
            + insert_space
            + pynutil.delete("zone:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_CHAR - NEMO_SPACE, 1)
            + delete_double_quote
        )
        optional_zone = pynini.closure(zone, 0, 1)
        optional_second = pynini.closure(
            pynini.closure(delete_space) + pynutil.insert(":") + (second @ add_leading_zero_to_double_digit),
            0,
            1,
        )

        graph_h = hour + pynutil.insert("h")
        graph_hms = (
            hour
            + pynini.closure(delete_space)
            + pynutil.insert(":")
            + (minute @ add_leading_zero_to_double_digit)
            + optional_second
        )
        graph_ms = (
            minute
            + pynini.closure(delete_space)
            + pynutil.insert("p")
            + (second @ add_leading_zero_to_double_digit)
            + pynutil.insert("s")
        )

        graph = pynini.union(graph_h, graph_ms, graph_hms) + optional_zone
        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
