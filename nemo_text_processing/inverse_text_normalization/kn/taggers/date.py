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

from nemo_text_processing.inverse_text_normalization.kn.graph_utils import (
    NEMO_KN_DIGIT,
    GraphFst,
    delete_required_space,
    insert_field,
    insert_space,
    integer_to_kannada,
)
from nemo_text_processing.inverse_text_normalization.kn.utils import get_abs_path


class DateFst(GraphFst):
    """
    Finite state transducer for classifying Kannada dates, e.g.
        ಹದಿನೈದು ಆಗಸ್ಟ್ ಹತ್ತೊಂಬತ್ತು ನಲವತ್ತೇಳು -> date { day: "೧೫" month: "ಆಗಸ್ಟ್" year: "೧೯೪೭" }
        ಆಗಸ್ಟ್ ಹದಿನೈದರಂದು
            -> date { month: "ಆಗಸ್ಟ್" day: "೧೫" morphosyntactic_features: "ರಂದು" preserve_order: true }

    A case ending on the last number is kept. A year alone is left to the cardinal grammar, which writes it the same way.

    Args:
        cardinal: CardinalFst
    """

    def __init__(self, cardinal: GraphFst):
        super().__init__(name="date", kind="classify")

        months = pynini.string_file(get_abs_path("data/date/months.tsv")).project("input")
        endings = pynini.string_file(get_abs_path("data/numbers/case_endings.tsv")).project("input")

        def numbers(first: int, last: int) -> pynini.FstLike:
            return pynini.union(*[integer_to_kannada(i) for i in range(first, last + 1)]).optimize()

        def field(name: str, number, stem) -> pynini.FstLike:
            """Number field, plain or with a case ending"""
            ending = insert_space + insert_field("morphosyntactic_features", endings)
            return insert_field(name, number) | insert_field(name, stem) + ending

        day_range = numbers(1, 31)
        day = cardinal.graph_two_digit @ day_range
        plain_day = insert_field("day", day)
        last_day = field("day", day, cardinal.graph_stem @ day_range)

        # ಎರಡು ಸಾವಿರದ ಹನ್ನೆರಡು, ಹತ್ತೊಂಬತ್ತು ನೂರ ನಲವತ್ತೇಳು and the short ಹತ್ತೊಂಬತ್ತು ನಲವತ್ತೇಳು.
        # The short form starts at 18, so that "ಮಾರ್ಚ್ ಹತ್ತು ಹನ್ನೆರಡು ಜನ" is not the year 1012
        # and years end at 2199, so that "ಮಾರ್ಚ್ ಎಂಟು ಒಂಬತ್ತು ಸಾವಿರ ಜನ" is not the year 9000
        four_digits = ("೧" + NEMO_KN_DIGIT | "೨" + pynini.union("೦", "೧")) + NEMO_KN_DIGIT**2
        century = (cardinal.graph_two_digit @ numbers(18, 20)) + delete_required_space
        year = cardinal.graph_positive @ four_digits | century + cardinal.graph_teens_and_ties
        year_stem = cardinal.graph_stem @ four_digits | century + (cardinal.graph_stem @ (NEMO_KN_DIGIT**2))
        last_year = field("year", year, year_stem)
        full_year = field("year", cardinal.graph_positive @ four_digits, cardinal.graph_stem @ four_digits)

        month = insert_field("month", months)
        space = delete_required_space + insert_space
        # the parser may reorder the fields otherwise
        keep_order = pynutil.insert(" preserve_order: true")

        graph = pynini.union(
            plain_day + space + month + keep_order,
            plain_day + space + month + space + last_year + keep_order,
            month + space + last_day + keep_order,
            month + space + plain_day + space + last_year + keep_order,
            # not the short form: "ಜೂನ್ ಇಪ್ಪತ್ತು ಹತ್ತು ಗಂಟೆಗೆ" is not the year 2010
            month + space + full_year + keep_order,
        )
        self.fst = self.add_tokens(graph).optimize()
