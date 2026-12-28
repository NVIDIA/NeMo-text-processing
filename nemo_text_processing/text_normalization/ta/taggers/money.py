# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
from pynini.lib import byte, pynutil

from nemo_text_processing.text_normalization.ta.graph_utils import (
    COMMA,
    NEMO_ALL_DIGIT,
    NEMO_ALL_ZERO,
    PERIOD,
    GraphFst,
    insert_space,
)
from nemo_text_processing.text_normalization.ta.utils import get_abs_path, load_labels


class MoneyFst(GraphFst):
    """
    Finite state transducer for classifying money, e.g.
        ₹௦.௫௦     -> money { currency_min: "பைசா" fractional_part: "ஐம்பது" }
        ₹௧௨௩.௫௭   -> money { currency_maj: "ரூபாய்" currency_min: "பைசா" integer_part: "நூற்று இருபத்திமூன்று" fractional_part: "ஐம்பத்தேழு" }
        ₹௧௦௦.௦௦   -> money { currency_maj: "ரூபாய்" integer_part: "நூறு" }
        ₹.௫௦      -> money { currency_min: "பைசா" fractional_part: "ஐம்பது" }
        ₹௧.௨௨௩    -> money { currency_maj: "ரூபாய்" integer_part: "ஒன்று" fractional_part: "இரண்டு இரண்டு மூன்று" }
        ₹.௨௨௩     -> money { currency_maj: "ரூபாய்" fractional_part: "இரண்டு இரண்டு மூன்று" }
        பை.௫௦௦    -> money { currency_min: "பைசா" fractional_part: "ஐநூறு" }

    Args:
        cardinal: CardinalFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, cardinal: GraphFst, deterministic: bool = True):
        super().__init__(name="money", kind="classify", deterministic=deterministic)

        rows = load_labels(get_abs_path("data/money/currency.tsv"))
        symbol_major = pynini.union(*[pynini.cross(s, f'currency_maj: "{maj}"') for s, maj, _ in rows])
        symbol_major_minor = pynini.union(
            *[pynini.cross(s, f'currency_maj: "{maj}" currency_min: "{mn}"') for s, maj, mn in rows]
        )
        symbol_minor = pynini.union(*[pynini.cross(s, f'currency_min: "{mn}"') for s, _, mn in rows])
        abbreviation_minor = (
            pynutil.insert('currency_min: "')
            + pynini.string_file(get_abs_path("data/money/currency_abbreviation.tsv"))
            + pynutil.insert('"')
        )

        latin_digit = pynini.intersect(NEMO_ALL_DIGIT, byte.DIGIT).optimize()
        tamil_digit = pynini.difference(NEMO_ALL_DIGIT, byte.DIGIT).optimize()
        nonzero = pynini.difference(NEMO_ALL_DIGIT, NEMO_ALL_ZERO).optimize()
        digits = pynini.closure(NEMO_ALL_DIGIT, 1)
        delete_zero = pynutil.delete(NEMO_ALL_ZERO)
        delete_point = pynutil.delete(PERIOD)

        oru = pynini.string_file(get_abs_path("data/numbers/special_units.tsv"))
        one = pynini.project(oru, "input")

        integer = nonzero + pynini.closure(NEMO_ALL_DIGIT | pynini.accep(COMMA))
        integer_words = pynini.compose(integer, cardinal.final_graph)
        integer_words_oru = oru | pynini.compose(pynini.difference(integer, one), cardinal.final_graph)
        zero_words = pynini.compose(NEMO_ALL_ZERO, cardinal.final_graph)

        pad_zero = pynini.union(
            *[
                pynini.intersect(nonzero, d) + pynutil.insert(pynini.intersect(NEMO_ALL_ZERO, d))
                for d in (latin_digit, tamil_digit)
            ]
        )
        paise_digits = (nonzero + NEMO_ALL_DIGIT) | (delete_zero + nonzero) | pad_zero
        paise_words = pynini.compose(
            paise_digits,
            oru | pynini.compose(pynini.difference(digits, one), cardinal.graph_without_leading_zeros),
        )

        long_fraction = pynini.difference(pynini.closure(NEMO_ALL_DIGIT, 3), pynini.closure(NEMO_ALL_ZERO)).optimize()
        decimal_words = pynini.compose(long_fraction, cardinal.single_digits_graph)

        zero_tail = pynini.closure(delete_point + pynini.closure(delete_zero, 1), 0, 1)

        integer_part = pynutil.insert('integer_part: "') + integer_words_oru + pynutil.insert('"')
        integer_part_or_zero = (
            pynutil.insert('integer_part: "') + (integer_words_oru | zero_words) + pynutil.insert('"')
        )
        integer_part_full = pynutil.insert('integer_part: "') + (integer_words | zero_words) + pynutil.insert('"')
        paise_part = pynutil.insert('fractional_part: "') + paise_words + pynutil.insert('"')
        decimal_part = pynutil.insert('fractional_part: "') + decimal_words + pynutil.insert('"')
        abbreviation_part = pynutil.insert('fractional_part: "') + integer_words_oru + pynutil.insert('"')

        major_only = symbol_major + insert_space + integer_part_or_zero + zero_tail
        major_minor = symbol_major_minor + insert_space + integer_part + delete_point + insert_space + paise_part
        minor_only = symbol_minor + insert_space + pynini.closure(delete_zero, 0, 1) + delete_point + paise_part
        decimal = symbol_major + insert_space + integer_part_full + delete_point + insert_space + decimal_part
        decimal_no_integer = symbol_major + insert_space + delete_point + decimal_part
        abbreviated_minor = abbreviation_minor + insert_space + abbreviation_part

        graph = major_only | major_minor | minor_only | decimal | decimal_no_integer | abbreviated_minor

        self.fst = self.add_tokens(graph).optimize()
