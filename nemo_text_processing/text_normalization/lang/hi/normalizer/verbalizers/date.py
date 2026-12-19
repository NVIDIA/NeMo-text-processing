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
    delete_space,
)
from nemo_text_processing.text_normalization.base import Date


class DateFst(Date):
    """
    Finite state transducer for verbalizing date, e.g.
        date { day: "एक" month: "अप्रैल" year: "दो हज़ार चौबीस" } -> "एक अप्रैल दो हज़ार चौबीस"
        date { month: "अप्रैल" day: "एक" year: "दो हज़ार चौबीस" } -> "अप्रैल एक दो हज़ार चौबीस"


    Args:
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["day", "month"],
        ["day", "month", "preserve_order"],
        ["day", "month", "year"],
        ["day", "month", "year", "preserve_order"],
        ["era"],
        ["era", "preserve_order"],
        ["month", "day"],
        ["month", "day", "preserve_order"],
        ["month", "day", "year"],
        ["month", "day", "year", "preserve_order"],
        ["month", "year"],
        ["month", "year", "preserve_order"],
    ]

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="date", deterministic=deterministic, weight=weight)

        day = pynutil.delete("day: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote

        month = pynutil.delete("month: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote

        year = pynutil.delete("year: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote

        graph_era = pynutil.delete("era: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote

        graph_dd_mm = day + NEMO_SPACE + month

        graph_mm_dd = month + NEMO_SPACE + day

        graph_dd_mm_yyyy = day + NEMO_SPACE + month + NEMO_SPACE + year

        graph_mm_dd_yyyy = month + NEMO_SPACE + day + NEMO_SPACE + year

        graph_mm_yyyy = month + NEMO_SPACE + year

        optional_preserve_order = pynini.closure(
            pynutil.delete("preserve_order:")
            + pynini.closure(delete_space)
            + pynutil.delete("true")
            + pynini.closure(delete_space)
            | pynutil.delete("field_order:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + NEMO_NOT_QUOTE
            + delete_double_quote
            + pynini.closure(delete_space)
        )

        self.graph = (
            (graph_dd_mm | graph_mm_dd | graph_dd_mm_yyyy | graph_mm_dd_yyyy | graph_mm_yyyy | graph_era)
            + pynini.closure(delete_space)
            + optional_preserve_order
        )

        final_graph = self.graph

        delete_tokens = self.delete_tokens(final_graph)

        self.fst = delete_tokens.optimize()
