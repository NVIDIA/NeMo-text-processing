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

from nemo_text_processing.text_normalization.base import MoneyRange, Range
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_DIGIT_ARABIC,
    TOKEN_CLOSE,
    TOKEN_OPEN,
    TokenFst,
    convert_space,
    delete_space,
)
from nemo_text_processing.text_normalization.lang.en.normalizer.verbalizers.date import DateFst as vDateFst
from nemo_text_processing.text_normalization.lang.en.normalizer.verbalizers.ordinal import OrdinalFst as vOrdinalFst
from nemo_text_processing.text_normalization.lang.en.normalizer.verbalizers.time import TimeFst as vTimeFst


class RangeFst(Range):
    """
    This class is a composite class of two other class instances

    Args:
        time: composed tagger and verbalizer
        date: composed tagger and verbalizer
        cardinal: tagger
        deterministic: if True will provide a single transduction option,
        for False multiple transduction are generated (used for audio-based normalization)
        lm: whether to use for hybrid LM
    """

    def __init__(
        self,
        time: TokenFst,
        date: TokenFst,
        cardinal: TokenFst,
        deterministic: bool = True,
        lm: bool = False,
    ):
        super().__init__(name="range", deterministic=deterministic)

        approx = pynini.cross("~", "approximately")

        # TIME
        time_graph = (
            time
            + pynini.closure(delete_space, 0, 1)
            + pynini.cross("-", " to ")
            + pynini.closure(delete_space, 0, 1)
            + time
        )
        self.graph = time_graph | (approx + time)

        cardinal = cardinal.graph_with_and
        # YEAR
        date_year_four_digit = (NEMO_DIGIT_ARABIC**4 + pynini.closure(pynini.accep("s"), 0, 1)) @ date
        date_year_two_digit = (NEMO_DIGIT_ARABIC**2 + pynini.closure(pynini.accep("s"), 0, 1)) @ date
        year_to_year_graph = (
            date_year_four_digit
            + pynini.closure(delete_space, 0, 1)
            + pynini.cross("-", " to ")
            + pynini.closure(delete_space, 0, 1)
            + (date_year_four_digit | date_year_two_digit | (NEMO_DIGIT_ARABIC**2 @ cardinal))
        )
        mid_year_graph = pynini.accep("mid") + pynini.cross("-", " ") + (date_year_four_digit | date_year_two_digit)

        self.graph |= year_to_year_graph
        self.graph |= mid_year_graph

        # ADDITION
        range_graph = cardinal + pynini.closure(pynini.cross("+", " plus ") + cardinal, 1)
        range_graph |= cardinal + pynini.closure(pynini.cross(" + ", " plus ") + cardinal, 1)
        range_graph |= approx + cardinal
        range_graph |= cardinal + (pynini.cross("...", " ... ") | pynini.accep(" ... ")) + cardinal

        if not deterministic or lm:
            # cardinal ----
            cardinal_to_cardinal_graph = (
                cardinal
                + pynini.closure(delete_space, 0, 1)
                + pynini.cross("-", pynini.union(" to ", " minus "))
                + pynini.closure(delete_space, 0, 1)
                + cardinal
            )

            range_graph |= cardinal_to_cardinal_graph | (
                cardinal
                + pynini.closure(delete_space, 0, 1)
                + pynini.cross(":", " to ")
                + pynini.closure(delete_space, 0, 1)
                + cardinal
            )

            # MULTIPLY
            for x in [" x ", "x"]:
                range_graph |= cardinal + pynini.cross(x, pynini.union(" by ", " times ")) + cardinal

            # 40x -> "40 times" ("40 x" cases is covered in serial)
            for x in [" x", "x"]:
                range_graph |= cardinal + pynini.cross(x, " times")

                # 5x to 7x-> five to seven x/times
                range_graph |= (
                    cardinal
                    + pynutil.delete(x)
                    + pynini.union(" to ", "-", " - ")
                    + cardinal
                    + pynini.cross(x, pynini.union(" x", " times"))
                )

            for x in ["*", " * "]:
                range_graph |= cardinal + pynini.closure(pynini.cross(x, " times ") + cardinal, 1)

            # supports "No. 12" -> "Number 12"
            range_graph |= (
                (pynini.cross(pynini.union("NO", "No"), "Number") | pynini.cross("no", "number"))
                + pynini.closure(pynini.union(". ", " "), 0, 1)
                + cardinal
            )

            for x in ["/", " / "]:
                range_graph |= cardinal + pynini.closure(pynini.cross(x, " divided by ") + cardinal, 1)

            # 10% to 20% -> ten to twenty percent
            range_graph |= (
                cardinal
                + pynini.closure(pynini.cross("%", " percent") | pynutil.delete("%"), 0, 1)
                + pynini.union(" to ", "-", " - ")
                + cardinal
                + pynini.cross("%", " percent")
            )

        self.graph |= range_graph

        self.graph = self.graph.optimize()
        graph = pynutil.insert("name: \"") + (self.graph @ convert_space).optimize() + pynutil.insert("\"")
        self.fst = graph.optimize()


class TimeDateRangeFst(Range):
    """
    RangeFst over the time and date taggers composed with their verbalizers, e.g. 1990-2000 -> 1990 to 2000 spoken.

    Args:
        time: TimeFst tagger
        date: DateFst tagger
        cardinal: CardinalFst tagger
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: weight in the tagger's union of classes
    """

    layout = [["name"]]

    def __init__(
        self,
        time: TokenFst,
        date: TokenFst,
        cardinal: TokenFst,
        deterministic: bool = True,
        weight: float = 0,
    ):
        super().__init__(name="range", deterministic=deterministic, weight=weight)
        v_date = vDateFst(ordinal=vOrdinalFst(deterministic=deterministic), deterministic=deterministic)
        self.fst = RangeFst(
            time=pynini.compose(time.fst, vTimeFst(deterministic=deterministic).fst),
            date=pynini.compose(date.fst, v_date.fst),
            cardinal=cardinal,
            deterministic=deterministic,
        ).fst


class MoneyRangeFst(MoneyRange):
    """
    Money tokens joined by a dash token, e.g. $150-$200 -> one hundred and fifty dollars to two hundred dollars.

    Args:
        money: MoneyFst tagger
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: weight in the tagger's union of classes
    """

    def __init__(self, money: TokenFst, deterministic: bool = True, weight: float = 0):
        super().__init__(name="money_range", deterministic=deterministic, weight=weight)
        dash = (pynutil.insert('name: "') + pynini.cross("-", "to") + pynutil.insert('"')).optimize()
        self.fst = pynini.closure(
            money.fst
            + pynutil.insert(" " + TOKEN_CLOSE)
            + pynutil.insert(" " + TOKEN_OPEN + " ")
            + dash
            + pynutil.insert(" " + TOKEN_CLOSE + " ")
            + pynutil.insert(TOKEN_OPEN + " ")
            + money.fst,
            1,
        )
