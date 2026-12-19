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

from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_DIGIT_DEVANAGARI,
    TokenFst,
    delete_double_quote,
    delete_space,
)
from nemo_text_processing.text_normalization.base import Time


class TimeFst(Time):
    """
    Finite state transducer for verbalizing time, e.g.
        e.g. time { hours: "४" minutes: "३०" } -> ०४:३०
        e.g. time { hours: "११" minutes: "३०" } -> ११:३०
        e.g. time { hours: "८" minutes: "१५" } -> ०८:१५
    """

    layout = [["hours", "minutes"]]

    def __init__(self, weight: float = 0):
        super().__init__(name="time", weight=weight)
        add_leading_zero_to_double_digit = (NEMO_DIGIT_DEVANAGARI + NEMO_DIGIT_DEVANAGARI) | (
            pynutil.insert("०") + NEMO_DIGIT_DEVANAGARI
        )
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
        graph = (
            (hour @ add_leading_zero_to_double_digit)
            + pynini.closure(delete_space)
            + pynutil.insert(":")
            + (minute @ add_leading_zero_to_double_digit)
        )

        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
