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

from nemo_text_processing.inverse_text_normalization.de.graph_utils import (
    NEMO_DIGIT,
    NEMO_SIGMA,
    NEMO_SPACE,
    GraphFst,
    convert_space,
    delete_zero_or_one_space,
)
from nemo_text_processing.inverse_text_normalization.de.utils import get_abs_path, load_labels


class RangeFst(GraphFst):
    """
    Finite state transducer for classifying German ranges, arithmetic expressions and decades
    Examples:
        zehn bis zwölf uhr -> tokens { name: "10–12 Uhr" }
        von zehn bis zwölf uhr -> tokens { name: "von 10 bis 12 Uhr" }
        neunzehnhundertneunzig bis zweitausend -> tokens { name: "1990–2000" }
        zwei komma fünf bis drei komma fünf prozent -> tokens { name: "2,5–3,5 %" }
        mitte der neunziger jahre -> tokens { name: "Mitte der 90er Jahre" }
        fünf bis siebenmal -> tokens { name: "5- bis 7-mal" }
        drei mal vier gleich zwölf -> tokens { name: "3 · 4 = 12" }
        circa zehn -> tokens { name: "ca. 10" }
        zehn bis zwanzig euro -> tokens { name: "10–20 €" }

    Args:
        time: composed time tagger and verbalizer
        date: composed date tagger and verbalizer
        cardinal: tagger
        measure: composed measure tagger and verbalizer
        decimal: composed decimal tagger and verbalizer
        money: composed money tagger and verbalizer
    """

    def __init__(
        self,
        time: GraphFst,
        date: GraphFst,
        cardinal: GraphFst,
        measure: GraphFst,
        decimal: GraphFst,
        money: GraphFst,
    ):
        super().__init__(name="range", kind="classify")

        cardinal = cardinal.graph_no_exception
        number = cardinal | decimal

        def spaced(symbols: "pynini.FstLike") -> "pynini.FstLike":
            return pynini.accep(NEMO_SPACE) + symbols + pynini.accep(NEMO_SPACE)

        approx = pynini.string_file(get_abs_path("data/range/approx.tsv")) + pynini.accep(NEMO_SPACE)

        time_without_uhr = time @ (NEMO_SIGMA + pynutil.delete(" Uhr"))

        bare_hour = cardinal @ pynini.union(*[str(x) for x in range(0, 25)])

        date_year_four_digit = date @ (NEMO_DIGIT**4)
        date_year_two_digit = cardinal @ (NEMO_DIGIT**2)

        def get_ranges(connector: "pynini.FstLike") -> "pynini.FstLike":
            time_range = (time_without_uhr | bare_hour) + connector + time
            year_range = date_year_four_digit + connector + (date_year_four_digit | date_year_two_digit)
            measure_range = number + connector + (measure | money)
            cardinal_range = number + connector + number
            return time_range | year_range | measure_range | cardinal_range

        # Without "von" the en dash ("Bis-Strich") replaces "bis", after "von" and "zwischen"
        # the words are kept (Duden): 10–12 Uhr, but von 10 bis 12 Uhr
        dash = pynini.string_file(get_abs_path("data/range/dash.tsv"))
        self.graph = get_ranges(pynutil.delete(NEMO_SPACE) + dash + pynutil.delete(NEMO_SPACE))
        for opening, connector in load_labels(get_abs_path("data/range/prepositions.tsv")):
            self.graph |= pynini.accep(f"{opening} ") + get_ranges(pynini.accep(f" {connector} "))

        self.graph |= approx + time

        tens = cardinal @ (NEMO_DIGIT + "0")
        decade = (tens | (date @ (NEMO_DIGIT**3 + "0"))) + pynini.accep("er") + pynini.closure(pynini.accep("n"), 0, 1)
        years = pynini.accep(NEMO_SPACE) + pynini.string_file(get_abs_path("data/range/decade_years.tsv"))
        period = pynini.string_file(get_abs_path("data/range/decade_periods.tsv")) + pynini.accep(NEMO_SPACE)
        article = pynini.string_file(get_abs_path("data/range/decade_articles.tsv")) + pynini.accep(NEMO_SPACE)
        # a bare "neunziger" can also be a person ("ein neunziger"), so an article or "jahre" is required
        decade_graph = (pynini.closure(period, 0, 1) + article + decade + pynini.closure(years, 0, 1)) | (
            decade + years
        )
        self.graph |= decade_graph

        operator = pynini.string_file(get_abs_path("data/range/operators.tsv"))
        # "mal" usually means "times" ("ich war drei mal da"), it is only safe inside an equation
        multiplication = pynini.string_file(get_abs_path("data/range/multiplication.tsv"))
        equals = pynini.string_file(get_abs_path("data/range/equals.tsv"))
        multiplier = pynini.string_file(get_abs_path("data/range/multiplier_suffixes.tsv"))

        range_graph = number + pynini.closure(spaced(operator) + number, 1)
        range_graph |= approx + number

        # Duden: the Ergänzungsstrich keeps the suffix at the second value only, fünf bis siebenmal -> 5- bis 7-mal
        range_graph |= (
            cardinal
            + pynutil.insert("-")
            + spaced(pynini.project(dash, "input"))
            + cardinal
            + delete_zero_or_one_space
            + pynutil.insert("-")
            + multiplier
        )

        range_graph |= number + pynini.closure(spaced(operator | multiplication) + number, 1) + spaced(equals) + number

        self.graph |= range_graph

        self.graph = self.graph.optimize()
        graph = pynutil.insert("name: \"") + convert_space(self.graph).optimize() + pynutil.insert("\"")
        self.fst = graph.optimize()
