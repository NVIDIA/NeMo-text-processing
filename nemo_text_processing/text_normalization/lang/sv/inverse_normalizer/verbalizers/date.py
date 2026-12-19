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
    NEMO_SPACE,
    TokenFst,
    delete_double_quote,
    delete_field,
    delete_space,
)
from nemo_text_processing.text_normalization.base import Date


class DateFst(Date):
    """
    Finite state transducer for verbalizing date, e.g.
        date { day: "1." month: "jan." preserve_order: true } -> 1. jan.
    """

    layout = [
        ["day", "month"],
        ["day", "month", "preserve_order"],
        ["year"],
        ["year", "era"],
        ["year", "era", "preserve_order"],
        ["year", "month", "day"],
        ["year", "month", "day", "era"],
        ["year", "month", "day", "era", "preserve_order"],
        ["year", "month", "day", "preserve_order"],
        ["year", "preserve_order"],
    ]

    def __init__(self, weight: float = 0):
        super().__init__(name="date", weight=weight)
        year = pynutil.delete("year: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        month = pynutil.delete("month: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        day = pynutil.delete("day: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        era = pynutil.delete("era: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        optional_era = pynini.closure(NEMO_SPACE + era, 0, 1)
        space_to_hyphen = pynini.cross(" ", "-")

        optional_preserve_order = pynini.closure(
            pynutil.delete(" preserve_order:")
            + pynini.closure(delete_space)
            + pynutil.delete("true")
            + pynini.closure(delete_space)
            | pynutil.delete(" field_order:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + NEMO_NOT_QUOTE
            + delete_double_quote
        )

        # day month
        year_era = year + optional_era + optional_preserve_order
        graph_dm = delete_field(day + NEMO_SPACE + month, "preserve_order")
        graph_ydm = year + space_to_hyphen + month + space_to_hyphen + day + optional_era + optional_preserve_order

        final_graph = graph_dm | graph_ydm | year_era

        delete_tokens = self.delete_tokens(final_graph)
        self.fst = delete_tokens.optimize()
