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
from pynini.examples import plurals
from pynini.lib import pynutil

from nemo_text_processing.text_normalization.base import Date
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_NOT_QUOTE,
    NEMO_SIGMA,
    TokenFst,
    delete_double_quote,
    delete_extra_space,
    delete_space,
)


class DateFst(Date):
    """
    Finite state transducer for verbalizing date, e.g.
        date { month: "february" day: "five" year: "twenty twelve" preserve_order: true } -> february fifth twenty twelve
        date { day: "five" month: "february" year: "twenty twelve" preserve_order: true } -> the fifth of february twenty twelve

    Args:
        ordinal: OrdinalFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        lm: whether to use for hybrid LM
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["day", "month"],
        ["day", "month", "preserve_order"],
        ["day", "month", "year"],
        ["day", "month", "year", "preserve_order"],
        ["month"],
        ["month", "day"],
        ["month", "day", "preserve_order"],
        ["month", "day", "year"],
        ["month", "day", "year", "preserve_order"],
        ["month", "preserve_order"],
        ["month", "year"],
        ["month", "year", "preserve_order"],
        ["text"],
        ["text", "preserve_order"],
        ["text", "year"],
        ["text", "year", "preserve_order"],
        ["year"],
        ["year", "preserve_order"],
    ]

    def __init__(self, ordinal: TokenFst, deterministic: bool = True, lm: bool = False, weight: float = 0):
        super().__init__(name="date", deterministic=deterministic, weight=weight)

        phrase = pynini.closure(NEMO_NOT_QUOTE, 1)
        day_cardinal = (
            pynutil.delete("day:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )
        day = day_cardinal @ ordinal.suffix
        period = (
            pynutil.delete("text:") + pynini.closure(delete_space) + delete_double_quote + phrase + delete_double_quote
        )
        month = (
            pynutil.delete("month:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + phrase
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

        # financial period
        graph_fy = (
            pynutil.insert("the ") + period + pynutil.insert(" of ") + pynini.closure(delete_extra_space + year, 0, 1)
        )

        # month (day) year
        graph_mdy = (
            month + pynini.closure(delete_extra_space + day, 0, 1) + pynini.closure(delete_extra_space + year, 0, 1)
        )
        # may 5 -> may five
        if not deterministic and not lm:
            graph_mdy |= (
                month
                + pynini.closure(delete_extra_space + day_cardinal, 0, 1)
                + pynini.closure(delete_extra_space + year, 0, 1)
            )

        # day month year
        graph_dmy = (
            pynutil.insert("the ")
            + day
            + delete_extra_space
            + pynutil.insert("of ")
            + month
            + pynini.closure(delete_extra_space + year, 0, 1)
        )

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
            (plurals._priority_union(graph_mdy, pynutil.add_weight(graph_dmy, 0.0001), NEMO_SIGMA) | year | graph_fy)
            + pynini.closure(delete_space)
            + optional_preserve_order
        )
        delete_tokens = self.delete_tokens(final_graph)
        self.fst = delete_tokens.optimize()
