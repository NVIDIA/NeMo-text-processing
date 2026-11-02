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
    NEMO_SIGMA,
    NEMO_SPACE,
    GraphFst,
    delete_space,
)
from nemo_text_processing.inverse_text_normalization.de.utils import get_abs_path


class DateFst(GraphFst):
    """
    Finite state transducer for classifying dates, e.g.
        vierundzwanzigster juli zwei tausend dreizehn -> date { day: "24." month: "Juli" year: "2013" }
        vierzehnter januar -> date { day: "14." month: "Januar" }
        zweiter dritter -> date { day: "2." month: "3." }
        januar zweitausendneun -> date { month: "Januar" year: "2009" }
        in achttausend vor christus -> date { text: "in" year: "8000" era: "v. Chr." }
        neunzehnhundertachtziger -> date { year: "1980" morphosyntactic_features: "er" }
        im zwanzigsten jahrhundert -> date { text: "im" year: "20. Jahrhundert" }

    Args:
        cardinal: CardinalFst
        ordinal: OrdinalFst
    """

    def __init__(self, cardinal: GraphFst, ordinal: GraphFst):
        super().__init__(name="date", kind="classify")
        graph_ordinals = ordinal.graph_ordinals

        graph_months = pynini.string_file(get_abs_path("data/date/months.tsv"))
        graph_eras = pynini.string_file(get_abs_path("data/date/eras.tsv"))
        graph_date_terms = pynini.string_file(get_abs_path("data/date/date_terms.tsv"))
        graph_year_cue_nouns = pynini.string_file(get_abs_path("data/date/year_cues_nouns.tsv"))
        graph_year_cues = graph_year_cue_nouns | pynini.string_file(
            get_abs_path("data/date/year_cues_prepositions.tsv")
        )
        graph_decade_suffixes = pynini.string_file(get_abs_path("data/date/decade_suffixes.tsv"))
        graph_hundert = pynini.string_file(get_abs_path("data/date/hundert.tsv"))
        graph_century_nouns = pynini.string_file(get_abs_path("data/date/centuries.tsv"))

        remove_separators = pynini.cdrewrite(
            pynutil.delete("."), NEMO_DIGIT, NEMO_DIGIT**3 + pynini.union(".", "[EOS]"), NEMO_SIGMA
        )
        graph_cardinals = (cardinal.graph_no_exception @ remove_separators).optimize()
        graph_1_digit = pynini.compose(graph_cardinals, NEMO_DIGIT).optimize()
        graph_2_digits = pynini.compose(graph_cardinals, NEMO_DIGIT**2).optimize()

        # 1100 - 1999 are read with the hundreds, a reading the cardinal grammar does not
        # produce, e.g. neunzehn hundert achtzig -> 1980
        nonzero_digit = pynini.difference(NEMO_DIGIT, pynini.accep("0"))
        year_group = graph_2_digits | (pynutil.insert("0") + pynini.compose(graph_1_digit, nonzero_digit))
        leading_group = graph_2_digits @ (pynini.accep("1") + nonzero_digit)

        graph_years = leading_group + delete_space + pynutil.delete(graph_hundert) + delete_space + year_group
        graph_years |= leading_group + delete_space + pynini.cross(graph_hundert, "00")

        # 2000 and up are read as ordinary cardinals, but only in context, otherwise a plain
        # four-digit number would read as a year instead of a cardinal
        graph_years |= pynutil.add_weight(pynini.compose(graph_cardinals, NEMO_DIGIT**4), 0.001)
        graph_years = graph_years.optimize()
        short_year_with_era = pynini.compose(graph_cardinals, pynini.closure(NEMO_DIGIT, 1, 4)).optimize()

        digits_1_to_31 = [str(digits) for digits in range(1, 32)]
        digits_1_to_12 = [str(digits) for digits in range(1, 13)]
        month_as_number = graph_ordinals @ (pynini.union(*digits_1_to_12) + pynini.accep("."))

        day = graph_ordinals @ (pynini.union(*digits_1_to_31) + pynini.accep("."))
        month = graph_months | month_as_number
        year = graph_years

        # a day must exist in its month, e.g. 31.11. or 30. Februar are rejected
        months_30_days = pynini.string_file(get_abs_path("data/date/months_30_days.tsv"))
        months_29_days = pynini.string_file(get_abs_path("data/date/months_29_days.tsv"))
        months_31_days = pynini.difference(NEMO_SIGMA, months_30_days | months_29_days)
        day_29 = graph_ordinals @ (pynini.union(*digits_1_to_31[:29]) + pynini.accep("."))
        day_30 = graph_ordinals @ (pynini.union(*digits_1_to_31[:30]) + pynini.accep("."))
        month_separator = pynutil.insert('"') + pynini.accep(NEMO_SPACE) + pynutil.insert('month: "')
        day_month = (
            (day_29 + month_separator + (month @ months_29_days))
            | (day_30 + month_separator + (month @ months_30_days))
            | (day + month_separator + (month @ months_31_days))
        )
        graph_day_month = pynutil.insert('day: "') + day_month + pynutil.insert('"')
        graph_day_month_year = (
            graph_day_month + pynini.accep(NEMO_SPACE) + pynutil.insert('year: "') + year + pynutil.insert('"')
        )
        graph_year = pynutil.insert('year: "') + year + pynutil.insert('"')
        graph_date = graph_day_month | graph_day_month_year | graph_year

        # a month is tied to the day or the year, so it is not denormalized out of context
        graph_month_year = (
            pynutil.insert('month: "')
            + month
            + pynutil.insert('"')
            + pynini.accep(NEMO_SPACE)
            + pynutil.insert('year: "')
            + year
            + pynutil.insert('"')
        )

        graph_date |= graph_month_year

        era = pynini.accep(NEMO_SPACE) + pynutil.insert('era: "') + graph_eras + pynutil.insert('"')
        optional_era = era.ques

        graph_date += optional_era

        graph_date |= pynutil.insert('year: "') + short_year_with_era + pynutil.insert('"') + era

        graph_text = pynutil.insert('text: "') + (graph_date_terms | graph_year_cues) + pynutil.insert('"')

        tens = pynini.compose(graph_2_digits, NEMO_DIGIT + pynini.accep("0")).optimize()
        graph_decades = (
            pynutil.insert('year: "')
            + (year | tens)
            + pynutil.insert('" morphosyntactic_features: "')
            + graph_decade_suffixes
            + (pynini.accep(NEMO_SPACE) + graph_year_cue_nouns).ques
            + pynutil.insert('"')
        )

        graph_centuries = (
            pynutil.insert('year: "')
            + graph_ordinals
            + pynini.accep(NEMO_SPACE)
            + graph_century_nouns
            + pynutil.insert('"')
        ) + optional_era

        graph_date |= graph_decades
        graph_date |= graph_centuries
        graph_date = (graph_text + pynini.accep(NEMO_SPACE)).ques + graph_date

        graph = self.add_tokens(graph_date)
        self.fst = graph.optimize()
