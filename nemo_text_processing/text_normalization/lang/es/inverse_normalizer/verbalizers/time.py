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
    NEMO_CHAR,
    NEMO_DIGIT_ARABIC,
    TokenFst,
    delete_double_quote,
    delete_space,
    insert_space,
)
from nemo_text_processing.text_normalization.base import Time


class TimeFst(Time):
    """
    Finite state transducer for verbalizing time,
        e.g. time { hours: "la 1" minutes: "10" } -> la 1:10
        e.g. time { hours: "la 1" minutes: "45" } -> la 1:45
    """

    def __init__(self, weight: float = 0):
        super().__init__(name="time", weight=weight)
        add_leading_zero_to_double_digit = (NEMO_DIGIT_ARABIC + NEMO_DIGIT_ARABIC) | (
            pynutil.insert("0") + NEMO_DIGIT_ARABIC
        )

        # hour may or may not include article ("la" or "las")
        article = pynini.union("la ", "las ", "La ", "Las ")

        hour = (
            pynutil.delete("hours:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(article, 0, 1)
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
        suffix = (
            pynini.closure(delete_space)
            + insert_space
            + pynutil.delete("suffix:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_CHAR - " ", 1)
            + delete_double_quote
        )
        optional_suffix = pynini.closure(suffix, 0, 1)
        zone = (
            pynini.closure(delete_space)
            + insert_space
            + pynutil.delete("zone:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_CHAR - " ", 1)
            + delete_double_quote
        )
        optional_zone = pynini.closure(zone, 0, 1)
        graph = (
            hour
            + pynini.closure(delete_space)
            + pynutil.insert(":")
            + (minute @ add_leading_zero_to_double_digit)
            + optional_suffix
            + optional_zone
        )
        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
