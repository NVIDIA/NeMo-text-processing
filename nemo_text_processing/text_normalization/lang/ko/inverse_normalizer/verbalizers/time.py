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

from nemo_text_processing.text_normalization.base import Time
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_DIGIT_ARABIC,
    NEMO_NOT_QUOTE,
    TokenFst,
    delete_double_quote,
    delete_space,
    insert_space,
)


class TimeFst(Time):
    """
    Finite state transducer for classifying time
        e.g. 열두시 삼십분 -> time { hours: "12" minutes: "30" }
        e.g. 12분전 -> time { minutes: "12" suffix: "전" }
        e.g. 새벽 두시 -> time { hours: "2" suffix: "새벽" }
        e.g. 두시반 -> time { hours: "2" minutes: "30" }
        e.g. 오후 두시반 -> time { prefix: "오후" hours: "2" minutes: "30" }
    """

    layout = [
        ["hours"],
        ["hours", "minutes"],
        ["hours", "minutes", "seconds"],
        ["hours", "minutes", "seconds", "suffix"],
        ["hours", "minutes", "suffix"],
        ["hours", "seconds"],
        ["hours", "seconds", "suffix"],
        ["hours", "suffix"],
        ["minutes"],
        ["minutes", "seconds"],
        ["minutes", "seconds", "suffix"],
        ["minutes", "suffix"],
        ["prefix", "hours"],
        ["prefix", "hours", "minutes"],
        ["prefix", "hours", "minutes", "seconds"],
        ["prefix", "hours", "minutes", "seconds", "suffix"],
        ["prefix", "hours", "minutes", "suffix"],
        ["prefix", "hours", "seconds"],
        ["prefix", "hours", "seconds", "suffix"],
        ["prefix", "hours", "suffix"],
        ["prefix", "minutes"],
        ["prefix", "minutes", "seconds"],
        ["prefix", "minutes", "seconds", "suffix"],
        ["prefix", "minutes", "suffix"],
        ["prefix", "seconds"],
        ["prefix", "seconds", "suffix"],
        ["seconds"],
        ["seconds", "suffix"],
    ]

    def __init__(self, weight: float = 0):
        super().__init__(name="time", weight=weight)

        hours_component = pynutil.delete("hours: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        minutes_component = pynutil.delete("minutes: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        seconds_component = pynutil.delete("seconds: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        suffix_component = pynutil.delete("suffix: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        prefix_component = pynutil.delete("prefix: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote

        # Add a leading zero to single-digit minutes/seconds
        single_digit = NEMO_DIGIT_ARABIC
        leading_zero = pynutil.insert("0") + single_digit
        add_leading_zero = pynini.union(single_digit @ leading_zero, pynini.closure(NEMO_DIGIT_ARABIC, 2))

        minutes = minutes_component @ add_leading_zero
        seconds = seconds_component @ add_leading_zero

        # Defining all the possible combinations
        path_h = hours_component + pynutil.insert(":00")
        path_m = minutes
        path_s = seconds

        path_hm = hours_component + pynini.closure(delete_space) + pynutil.insert(":") + minutes
        path_hs = (
            hours_component
            + pynini.closure(delete_space)
            + pynutil.insert(":")
            + pynutil.insert("00")
            + pynini.closure(delete_space)
            + pynutil.insert(":")
            + seconds
        )
        path_ms = minutes + pynini.closure(delete_space) + pynutil.insert(":") + seconds

        path_hms = (
            hours_component
            + pynini.closure(delete_space)
            + pynutil.insert(":")
            + minutes
            + pynini.closure(delete_space)
            + pynutil.insert(":")
            + seconds
        )

        time_graph = pynini.union(path_h, path_m, path_s, path_hm, path_hs, path_ms, path_hms)

        # Adding prefix and suffix space
        optional_prefix_out = pynini.closure(pynini.closure(delete_space) + prefix_component, 0, 1)
        optional_suffix_out = pynini.closure(pynini.closure(delete_space) + insert_space + suffix_component, 0, 1)

        final_graph = optional_prefix_out + time_graph + optional_suffix_out
        self.fst = self.delete_tokens(pynini.closure(delete_space) + final_graph).optimize()
