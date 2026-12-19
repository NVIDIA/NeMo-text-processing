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
from nemo_text_processing.text_normalization.base import Date


class DateFst(Date):
    """
    Finite state transducer for verbalizing date, e.g.
        date { year: "1798" month: "5" day: "30" } -> 1798年5月30日
        date { year: "1798" month: "5" } -> 1798年5月
        date { month: "5" day: "30" } -> 5月30日
    """

    layout = [
        ["day"],
        ["era", "day"],
        ["era", "month"],
        ["era", "month", "day"],
        ["era", "year"],
        ["era", "year", "month"],
        ["era", "year", "month", "day"],
        ["month"],
        ["month", "day"],
        ["year"],
        ["year", "month"],
        ["year", "month", "day"],
    ]

    def __init__(self, weight: float = 0):
        super().__init__(name="date", weight=weight)

        # removing tokenization for year, month and day
        year = (
            pynutil.delete("year:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + pynini.closure(delete_space)
            + delete_double_quote
        )
        month = (
            pynutil.delete("month:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + pynini.closure(delete_space)
            + delete_double_quote
        )
        day = (
            pynutil.delete("day:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + pynini.closure(delete_space)
            + delete_double_quote
        )
        era = pynutil.delete("era:")
        bc = (
            era
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.cross("A.D.", "公元")
            + delete_double_quote
        )
        ad = (
            era
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.cross("B.C.", "公元前")
            + delete_double_quote
        )

        # combining above 3 for variations
        graph_ymd = (
            year
            + pynutil.insert("年")
            + pynini.closure(delete_space)
            + month
            + pynutil.insert("月")
            + pynini.closure(delete_space)
            + day
            + pynutil.insert("日")
        )
        graph_ym = year + pynutil.insert("年") + pynini.closure(delete_space) + month + pynutil.insert("月")
        graph_md = month + pynutil.insert("月") + pynini.closure(delete_space) + day + pynutil.insert("日")
        graph_year = year + pynutil.insert("年")
        graph_month = month + pynutil.insert("月")
        graph_day = day + pynutil.insert("日")
        graph_era = bc | ad

        optional_era = pynini.closure(graph_era)

        final_graph = (
            optional_era
            + pynini.closure(delete_space)
            + (graph_ymd | graph_ym | graph_md | graph_year | graph_month | graph_day)
        )

        delete_tokens = self.delete_tokens(final_graph)
        self.fst = delete_tokens.optimize()
