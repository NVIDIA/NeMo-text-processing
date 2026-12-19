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
    delete_extra_space,
    delete_space,
)
from nemo_text_processing.text_normalization.base import Date


class DateFst(Date):
    """
    Finite state transducer for verbalizing date, e.g.
        date { month: "जनवरी" day: "५" year: "२०१२" preserve_order: true } -> जनवरी ५ २०१२
        date { day: "५" month: "जनवरी" year: "२०१२" preserve_order: true } -> ५ जनवरी २०१२
    """

    layout = [
        ["day"],
        ["day", "month"],
        ["day", "month", "preserve_order"],
        ["day", "month", "text", "year"],
        ["day", "month", "text", "year", "preserve_order"],
        ["day", "month", "year"],
        ["day", "month", "year", "preserve_order"],
        ["day", "month", "year", "text"],
        ["day", "month", "year", "text", "preserve_order"],
        ["day", "preserve_order"],
        ["era", "morphosyntactic_features", "text"],
        ["era", "morphosyntactic_features", "text", "preserve_order"],
        ["month"],
        ["month", "day"],
        ["month", "day", "preserve_order"],
        ["month", "day", "text", "year"],
        ["month", "day", "text", "year", "preserve_order"],
        ["month", "day", "year"],
        ["month", "day", "year", "preserve_order"],
        ["month", "preserve_order"],
        ["month", "text", "year"],
        ["month", "text", "year", "preserve_order"],
        ["month", "year"],
        ["month", "year", "preserve_order"],
        ["month", "year", "text"],
        ["month", "year", "text", "preserve_order"],
        ["text", "year"],
        ["text", "year", "preserve_order"],
        ["year"],
        ["year", "preserve_order"],
        ["year", "text"],
        ["year", "text", "preserve_order"],
    ]

    def __init__(self, cardinal: TokenFst, ordinal: TokenFst, weight: float = 0):
        super().__init__(name="date", weight=weight)
        month = (
            pynutil.delete("month:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )
        day = (
            pynutil.delete("day:")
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
        period = (
            pynutil.delete("text:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )
        era = (
            pynutil.delete("era:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )
        morpho_features = (
            pynutil.delete("morphosyntactic_features:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )

        graph_fy = year
        graph_fy |= period + pynini.closure(delete_space) + year

        # century
        graph_century = year + delete_extra_space + period

        # month (day) year
        graph_mdy = month + delete_extra_space + day + pynutil.insert(",") + delete_extra_space + year

        # (day) month year
        graph_dmy = day + delete_extra_space + month + pynutil.insert(",") + delete_extra_space + year

        # day month year century
        graph_dmyc = (
            day
            + delete_extra_space
            + month
            + pynutil.insert(",")
            + delete_extra_space
            + year
            + delete_extra_space
            + period
        )

        # month year
        graph_my = month + pynini.closure(delete_extra_space + year, 0, 1)

        # month year century
        graph_myc = month + pynutil.insert(",") + delete_extra_space + year + delete_extra_space + period

        # month day
        graph_md = month + pynini.closure(delete_extra_space + day, 0, 1)

        # day month
        graph_dm = day + pynini.closure(delete_extra_space + month, 0, 1)

        # year range
        graph_year_range = year

        # ordinal century
        graph_ordinal_century = era + pynini.closure(delete_space) + morpho_features + delete_extra_space + period

        # graph_ordinal_range = graph_ordinal + delete_extra_space + period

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
            (
                graph_fy
                | graph_mdy
                | graph_dmy
                | graph_my
                | graph_md
                | graph_dm
                | graph_century
                | graph_dmyc
                | graph_myc
                | graph_year_range
                | graph_ordinal_century
            )
            + pynini.closure(delete_space)
            + optional_preserve_order
        )

        delete_tokens = self.delete_tokens(final_graph)
        self.fst = delete_tokens.optimize()
