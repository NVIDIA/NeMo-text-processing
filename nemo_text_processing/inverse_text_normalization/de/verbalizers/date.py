# Copyright (c) 2021, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

from nemo_text_processing.inverse_text_normalization.de.graph_utils import (
    NEMO_DIGIT,
    NEMO_NOT_QUOTE,
    NEMO_SPACE,
    GraphFst,
    delete_space,
)
from nemo_text_processing.inverse_text_normalization.de.utils import get_abs_path


class DateFst(GraphFst):
    """
    Finite state transducer for verbalizing dates, e.g.
        date { day: "24." month: "Juli" year: "2013" } -> 24. Juli 2013
        date { day: "14." month: "Januar" } -> 14. Januar
        date { day: "2." month: "3." } -> 02.03.
        date { month: "Januar" year: "2009" } -> Januar 2009
        date { year: "2020" } -> 2020
        date { year: "1980" morphosyntactic_features: "er" } -> 1980er
        date { text: "in" year: "8000" era: "v. Chr." } -> in 8000 v. Chr.
    """

    def __init__(self):
        super().__init__(name="date", kind="verbalize")
        period = pynini.accep(".")
        numeric_no_leading_zero = ((NEMO_DIGIT) | (NEMO_DIGIT**2)) + period
        numeric_leading_zero = ((pynutil.insert("0") + NEMO_DIGIT) | (NEMO_DIGIT**2)) + period
        year_acceptor = NEMO_DIGIT**4
        short_year_acceptor = pynini.closure(NEMO_DIGIT, 1, 4)
        decade_acceptor = year_acceptor | NEMO_DIGIT**2
        not_quote = pynini.closure(NEMO_NOT_QUOTE, 1)
        # only the month is matched against the data file, because the numeric form takes a
        # leading zero and the month name does not
        month_acceptor = pynini.project(pynini.string_file(get_abs_path("data/date/months.tsv")), "output")

        graph_day = (
            pynutil.delete("day:") + delete_space + pynutil.delete('"') + numeric_no_leading_zero + pynutil.delete('"')
        )

        graph_day_leading_zero = (
            pynutil.delete("day:") + delete_space + pynutil.delete('"') + numeric_leading_zero + pynutil.delete('"')
        )

        graph_month_numeric_leading_zero = (
            pynutil.delete("month:") + delete_space + pynutil.delete('"') + numeric_leading_zero + pynutil.delete('"')
        )

        graph_month_name = (
            pynutil.delete("month:") + delete_space + pynutil.delete('"') + month_acceptor + pynutil.delete('"')
        )

        graph_year = pynutil.delete("year:") + delete_space + pynutil.delete('"') + year_acceptor + pynutil.delete('"')

        graph_era = (
            pynini.accep(NEMO_SPACE)
            + pynutil.delete("era:")
            + delete_space
            + pynutil.delete('"')
            + not_quote
            + pynutil.delete('"')
        )

        graph_text = pynutil.delete('text: "') + not_quote + pynutil.delete('"') + pynini.accep(NEMO_SPACE)

        graph_day_month_numeric = (
            graph_day_leading_zero + pynutil.delete(NEMO_SPACE) + graph_month_numeric_leading_zero
        )
        graph_day_month_written = graph_day + pynini.accep(NEMO_SPACE) + graph_month_name
        graph_day_month = graph_day_month_numeric | graph_day_month_written

        graph_month_year_numeric = graph_month_numeric_leading_zero + pynutil.delete(NEMO_SPACE) + graph_year
        graph_month_year_written = graph_month_name + pynini.accep(NEMO_SPACE) + graph_year
        graph_month_year = graph_month_year_numeric | graph_month_year_written

        graph_day_month_year_numeric = (
            graph_day_leading_zero
            + pynutil.delete(NEMO_SPACE)
            + graph_month_numeric_leading_zero
            + pynutil.delete(NEMO_SPACE)
            + graph_year
        )
        graph_day_month_year_written = (
            graph_day + pynini.accep(NEMO_SPACE) + graph_month_name + pynini.accep(NEMO_SPACE) + graph_year
        )
        graph_day_month_year = graph_day_month_year_numeric | graph_day_month_year_written

        graph_decades = (
            pynutil.delete('year: "')
            + decade_acceptor
            + pynutil.delete('" morphosyntactic_features: "')
            + not_quote
            + pynutil.delete('"')
        )

        graph_numeric = (graph_day_month | graph_month_year | graph_day_month_year | graph_year) + graph_era.ques

        graph_centuries = (
            pynutil.delete('year: "')
            + numeric_no_leading_zero
            + pynini.accep(NEMO_SPACE)
            + not_quote
            + pynutil.delete('"')
        ) + graph_era.ques

        short_year_with_era = (
            pynutil.delete("year:")
            + delete_space
            + pynutil.delete('"')
            + short_year_acceptor
            + pynutil.delete('"')
            + graph_era
        )

        graph_date = graph_text.ques + (graph_numeric | graph_decades | graph_centuries | short_year_with_era)

        delete_tokens = self.delete_tokens(graph_date)
        self.fst = delete_tokens.optimize()
