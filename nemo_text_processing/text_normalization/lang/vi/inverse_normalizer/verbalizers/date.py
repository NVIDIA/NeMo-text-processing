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

from nemo_text_processing.text_normalization.base import Date
from nemo_text_processing.text_normalization.base.graph_utils import NEMO_NOT_QUOTE, TokenFst, delete_double_quote
from nemo_text_processing.text_normalization.lang.vi.graph_utils import delete_space


class DateFst(Date):
    """
    Finite state transducer for verbalizing date, e.g.
        date { month: "1" year: "2012"} -> tháng 1 năm 2012
        date { day: "5" month: "10" year: "2021" preserve_order: true } -> 5 tháng 10 năm 2021
    """

    layout = [
        ["day", "month"],
        ["day", "month", "preserve_order"],
        ["day", "month", "year"],
        ["day", "month", "year", "preserve_order"],
        ["month"],
        ["month", "preserve_order"],
        ["month", "year"],
        ["month", "year", "preserve_order"],
        ["year"],
        ["year", "preserve_order"],
    ]

    def __init__(self, weight: float = 0):
        super().__init__(name="date", weight=weight)
        day = (
            pynutil.delete("day:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )
        month = (
            pynutil.delete("month:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )
        year = (
            pynutil.delete("year:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + pynini.closure(delete_space)
            + delete_double_quote
        )

        # (day) month year
        # day month
        graph_dm = day + pynini.closure(delete_space) + pynutil.insert(" tháng ") + month
        graph_dmy = graph_dm + pynini.closure(delete_space) + pynutil.insert(" năm ") + year
        graph_m = pynutil.insert("tháng ") + month
        graph_my = pynutil.insert("tháng ") + month + pynini.closure(delete_space) + pynutil.insert(" năm ") + year
        graph_y = pynutil.insert("năm ") + year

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

        final_graph = (
            pynini.union(graph_y, graph_m, graph_dm, graph_dmy, graph_my)
            + pynini.closure(delete_space)
            + optional_preserve_order
        )

        delete_tokens = self.delete_tokens(final_graph)
        self.fst = delete_tokens.optimize()
