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
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_NOT_QUOTE,
    TokenFst,
    delete_double_quote,
    delete_space,
    delete_zero_or_one_space,
    insert_hyphen,
    insert_space,
)


class DateFst(Date):
    """
    Finite state transducer for verbalizing date,
        e.g. { day_prefix: "ה" day: "1" month_prefix: "ב" month: "6" year: "2012" } -> ה-1.6.2012
    """

    layout = [
        ["day", "month"],
        ["day", "month", "year"],
        ["month"],
        ["month", "year"],
        ["morphosyntactic_features", "day", "month"],
        ["morphosyntactic_features", "day", "month", "year"],
        ["morphosyntactic_features", "month"],
        ["morphosyntactic_features", "month", "year"],
        ["morphosyntactic_features", "year"],
    ]

    def __init__(self, weight: float = 0):
        super().__init__(name="date", weight=weight)

        day_prefix = (
            pynutil.delete("morphosyntactic_features:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + insert_hyphen
            + delete_double_quote
        )

        day = (
            pynutil.delete("day:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1, 2)
            + pynutil.insert(".")
            + delete_double_quote
            + pynini.closure(delete_space)
        )

        month_prefix = (
            pynutil.delete("morphosyntactic_features:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
            + pynini.closure(delete_space)
        )

        month = (
            pynutil.delete("month:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )

        year_prefix = (
            pynutil.delete("morphosyntactic_features:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 3)
            + delete_double_quote
            + pynini.closure(delete_space)
        )

        year = (
            pynutil.delete("year:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )

        #######################
        # DATE FORMATS GRAPHS #
        #######################

        # day and month only
        graph_dm = (
            pynini.closure(day_prefix + delete_zero_or_one_space, 0, 1)
            + day
            + pynini.closure(delete_zero_or_one_space, 0, 1)
            + month
            + delete_zero_or_one_space
        )

        # day month and year
        graph_dmy = graph_dm + pynini.closure(delete_space) + pynutil.insert(".") + delete_zero_or_one_space + year

        # only month and year
        graph_my = (
            pynini.closure(month_prefix + delete_zero_or_one_space, 0, 1)
            + month
            + insert_space
            + pynini.closure(delete_zero_or_one_space + year, 0, 1)
        )

        # only year
        graph_y_only = year_prefix + insert_space + year

        final_graph = (graph_dm | graph_dmy | graph_my | graph_y_only) + pynini.closure(delete_space)

        delete_tokens = self.delete_tokens(final_graph)
        self.fst = delete_tokens.optimize()
