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
from pynini.lib import pynutil, rewrite

from nemo_text_processing.text_normalization.en.graph_utils import NEMO_CHAR, NEMO_DIGIT, NEMO_SPACE, GraphFst
from nemo_text_processing.text_normalization.en.utils import load_labels
from nemo_text_processing.text_normalization.tr.graph_utils import APOSTROPHE, SUFFIX, attach_suffix
from nemo_text_processing.text_normalization.tr.utils import get_abs_path


class DateFst(GraphFst):
    """
    Finite state transducer for classifying dates, e.g.
        "14.03.1988" -> date { day: "on dört" month: "mart" year: "bin dokuz yüz seksen sekiz" preserve_order: true }
        "05/12/2026" -> date { day: "beş" month: "aralık" year: "iki bin yirmi altı" preserve_order: true }
        "2026-03-15" -> date { day: "on beş" month: "mart" year: "iki bin yirmi altı" preserve_order: true }
        "14 Mart 2026" -> date { day: "on dört" month: "mart" year: "iki bin yirmi altı" preserve_order: true }
        "01.01.2027'de" -> date { day: "bir" month: "ocak" year: "iki bin yirmi yedide" preserve_order: true }
        "15 Kasım'da" -> date { day: "on beş" month: "kasımda" preserve_order: true }

    Turkish reads day, month, year. In ISO dates (year first) the day and month are enumerated so the tagger can
    emit them first.

    Args:
        cardinal: CardinalFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, cardinal: GraphFst, deterministic: bool = True):
        super().__init__(name="date", kind="classify", deterministic=deterministic)

        month_numbers = load_labels(get_abs_path("data/dates/months.tsv"))
        month_names = pynini.string_file(get_abs_path("data/dates/month_names.tsv"))

        day_values = [str(d) for d in range(1, 32)]
        day_digits = pynini.union(*day_values, *[f"0{d}" for d in range(1, 10)])
        day = (day_digits @ (pynini.closure(pynutil.delete("0"), 0, 1) + cardinal.graph)).optimize()

        month_digits = pynini.union(
            *[n for n, _ in month_numbers],
            *[f"0{n}" for n, _ in month_numbers if len(n) == 1],
        )
        month = (
            month_digits @ (pynini.closure(pynutil.delete("0"), 0, 1) + pynini.string_map(month_numbers))
        ).optimize()

        year_digits = pynini.union("1", "2") + NEMO_DIGIT**3
        plain_year = (year_digits @ cardinal.graph).optimize()
        year = plain_year | attach_suffix(plain_year)
        # "14.03.88": a two-digit year is read as written
        short_year = (NEMO_DIGIT**2 @ cardinal.two_digits).optimize()
        short_year |= attach_suffix(short_year)

        def field(name, graph, first=False):
            return pynutil.insert(("" if first else " ") + f'{name}: "') + graph + pynutil.insert('"')

        preserve = pynutil.insert(" preserve_order: true")

        numeric = []
        for sep in [".", "/", "-"]:
            years = year | short_year if sep != "-" else year
            numeric.append(
                field("day", day, first=True)
                + pynutil.delete(sep)
                + field("month", month)
                + pynutil.delete(sep)
                + field("year", years)
            )
        numeric = pynini.union(*numeric)

        # ISO: the day and month come last in writing but first in speech, so they are enumerated; a suffix written
        # after the day goes on the year, the last word read ("2026-03-15'te" -> "... iki bin yirmi altıda")
        iso_year = plain_year + pynutil.delete("-" + NEMO_DIGIT**2 + "-" + NEMO_DIGIT**2)
        iso_year = (iso_year | attach_suffix(iso_year)).optimize()
        # Each branch inserts its day and month and copies the input; one composition then reads the year.
        branches = []
        for month_number, month_name in month_numbers:
            for day_value in day_values:
                spoken_day = rewrite.top_rewrite(day_value, cardinal.graph)
                branches.append(
                    pynutil.insert(f'day: "{spoken_day}" month: "{month_name}" year: "')
                    + year_digits
                    + f"-{int(month_number):02d}-{int(day_value):02d}"
                    + pynini.closure(APOSTROPHE + SUFFIX, 0, 1)
                )
        read_year = pynini.closure(pynini.difference(NEMO_CHAR, NEMO_DIGIT)) + iso_year + pynutil.insert('"')
        iso = pynini.compose(pynini.union(*branches).optimize(), read_year)

        month_name = month_names | attach_suffix(month_names)
        textual = (
            field("day", day, first=True)
            + pynutil.delete(NEMO_SPACE)
            + field("month", month_name)
            + pynini.closure(pynutil.delete(NEMO_SPACE) + field("year", year), 0, 1)
        )

        # month and year only, as on a card: "08/2028" -> "ağustos iki bin yirmi sekiz"; the month is written with two
        # digits and the year is 19xx or 20xx, so that fractions such as "1/1000" are not taken for dates
        two_digit_month = pynini.compose(NEMO_DIGIT**2, month)
        modern_year = pynini.compose(pynini.union("19", "20") + NEMO_DIGIT**2, plain_year)
        month_year = (
            field("month", two_digit_month, first=True)
            + pynutil.delete("/")
            + field("year", modern_year | attach_suffix(modern_year))
        )

        self.graph = (numeric | iso | textual | month_year) + preserve
        self.fst = self.add_tokens(self.graph).optimize()
