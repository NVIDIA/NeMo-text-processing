# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# Copyright 2024 and onwards Google, Inc.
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
    TokenFst,
    delete_extra_space,
    delete_space,
    get_abs_path,
    insert_space,
)
from nemo_text_processing.text_normalization.lang.hi.graph_utils import (
    DEVANAGARI_DIGIT,
    NEMO_DIGIT_DEVANAGARI,
    integer_to_devanagari,
)
from nemo_text_processing.text_normalization.base import Date


class DateFst(Date):
    """
        Finite state transducer for classifying date,
        e.g. पांच जनवरी दो हज़ार बारह -> date { month: "जनवरी" day: "५" year: "२०१२" preserve_order: true }
        e.g. दो हज़ार बारह -> date { year: "२०१२" preserve_order: true }
    Args:
        cardinal: CardinalFst
        ordinal: OrdinalFst
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["day", "month"],
        ["day", "month", "year"],
        ["day", "month", "year", "text"],
        ["era", "morphosyntactic_features", "text"],
        ["month", "day", "preserve_order"],
        ["month", "day", "year", "preserve_order"],
        ["month", "year"],
        ["month", "year", "text"],
        ["year"],
        ["year", "text"],
    ]

    def __init__(self, cardinal: TokenFst, ordinal: TokenFst, weight: float = 0):
        super().__init__(name="date", weight=weight)

        graph_year = pynutil.add_weight(
            pynini.compose(cardinal.graph_no_exception, pynini.closure(NEMO_DIGIT_DEVANAGARI, 1, 4)), 0.03
        )
        cardinal_graph = cardinal.graph_no_exception

        month_graph = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.hi.inverse_normalizer", "data/date/months.tsv")
        )

        graph_date_days = cardinal.graph_digit | cardinal.graph_teens_and_ties
        date_days = pynini.union(*[integer_to_devanagari(i) for i in range(1, 32)]).optimize()
        graph_date_days = graph_date_days @ date_days

        graph_century = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.hi.inverse_normalizer", "data/date/century.tsv")
        ).invert()
        graph_morph_features = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.hi.inverse_normalizer",
                "data/ordinals/morph_features.tsv",
            )
        )

        self.day = pynutil.insert("day: \"") + graph_date_days + pynutil.insert("\" ")
        self.month = pynutil.insert("month: \"") + month_graph + pynutil.insert("\" ")
        self.year = pynutil.insert("year: \"") + graph_year + pynutil.insert("\" ")
        self.year_range = (
            pynutil.insert("year: \"")
            + graph_year
            + pynini.closure(delete_space)
            + pynini.cross("से", "-")
            + pynini.closure(delete_space)
            + graph_year
            + pynini.closure(delete_space)
            + pynutil.insert("\" ")
        )
        self.century = pynutil.insert("text: \"") + graph_century + pynutil.insert("\" ")
        self.ordinal_century = pynutil.insert("era: \"") + cardinal_graph + pynutil.insert("\" ")
        self.morpho_graph = (
            pynutil.insert("morphosyntactic_features: \"") + graph_morph_features + pynutil.insert("\"")
        )
        graph_day_month = self.day + pynini.closure(delete_space) + self.month
        graph_month_day = self.month + pynini.closure(delete_space) + self.day
        graph_month_day += pynutil.insert(" preserve_order: true")
        graph_day_month_year = (
            self.day + pynini.closure(delete_space) + self.month + pynini.closure(delete_space) + self.year
        )
        graph_month_day_year = (
            self.month + pynini.closure(delete_space) + self.day + pynini.closure(delete_space) + self.year
        )
        graph_month_day_year += pynutil.insert(" preserve_order: true")
        graph_month_year = self.month + pynini.closure(delete_space) + self.year
        graph_saal = self.year
        graph_AD_BC = self.year + pynini.closure(delete_space) + self.century
        graph_day_month_year_century = (
            self.day
            + pynini.closure(delete_space)
            + self.month
            + pynini.closure(delete_space)
            + self.year
            + pynini.closure(delete_space)
            + self.century
        )
        graph_month_year_century = (
            self.month + pynini.closure(delete_space) + self.year + pynini.closure(delete_space) + self.century
        )
        graph_year_range = self.year_range
        graph_year_range_century = self.year_range + pynini.closure(delete_space) + self.century

        graph_ordinal_century = self.ordinal_century + self.morpho_graph + delete_extra_space + self.century

        graph_ordinal_century = self.ordinal_century + self.morpho_graph + delete_extra_space + self.century
        graph_date_exceptions = (
            self.month + pynini.closure(delete_space) + pynutil.delete("की") + pynini.closure(delete_space) + self.day
        )
        graph_date_exceptions += pynutil.insert("preserve_order: true")

        graph = (
            graph_day_month
            | graph_month_day
            | graph_day_month_year
            | graph_month_day_year
            | graph_month_year
            | graph_saal
            | graph_AD_BC
            | graph_day_month_year_century
            | graph_month_year_century
            | graph_year_range
            | graph_year_range_century
            | graph_ordinal_century
            | graph_date_exceptions
        )
        final_graph = self.add_tokens(graph)
        self.fst = final_graph
