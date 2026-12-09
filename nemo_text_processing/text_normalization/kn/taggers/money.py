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

from nemo_text_processing.text_normalization.kn.graph_utils import (
    COMMA,
    MINUS,
    NEMO_ALL_DIGIT,
    NEMO_ALL_ZERO,
    NEMO_DIGIT,
    PERIOD,
    GraphFst,
    insert_space,
)
from nemo_text_processing.text_normalization.kn.utils import get_abs_path, load_labels


class MoneyFst(GraphFst):
    """
    Finite state transducer for classifying money, e.g.
        ₹೧೨೩      -> money { currency_maj: "ರೂಪಾಯಿ" integer_part: "ನೂರ ಇಪ್ಪತ್ತಮೂರು" }
        ₹೦.೫೦     -> money { currency_min: "ಪೈಸೆ" fractional_part: "ಐವತ್ತು" }
        ₹೧೨೩.೫೭     -> money { currency_maj: "ರೂಪಾಯಿ" currency_min: "ಪೈಸೆ" integer_part: "ನೂರ ಇಪ್ಪತ್ತಮೂರು" fractional_part: "ಐವತ್ತೇಳು" }
        ₹೧೦೦.೦೦     -> money { currency_maj: "ರೂಪಾಯಿ" integer_part: "ನೂರು" }
        ₹.೫೦       -> money { currency_min: "ಪೈಸೆ" fractional_part: "ಐವತ್ತು" }
        ₹೧.೨೨೩      -> money { currency_maj: "ರೂಪಾಯಿ" integer_part: "ಒಂದು" fractional_part: "ಎರಡು ಎರಡು ಮೂರು" }
        ₹.೨೨೩       -> money { currency_maj: "ರೂಪಾಯಿ" fractional_part: "ಎರಡು ಎರಡು ಮೂರು" }

    Args:
        cardinal: CardinalFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, cardinal: GraphFst, deterministic: bool = True):
        super().__init__(name="money", kind="classify", deterministic=deterministic)

        major_graph = pynini.string_file(get_abs_path("data/money/currency_major.tsv"))
        minor_graph = pynini.string_file(get_abs_path("data/money/currency_minor.tsv"))
        symbols = load_labels(get_abs_path("data/money/currency_major.tsv"))

        nonzero = NEMO_ALL_DIGIT - NEMO_ALL_ZERO
        period = pynini.accep(PERIOD)

        major = pynutil.insert('currency_maj: "') + major_graph + pynutil.insert('"')
        minor = pynutil.insert('currency_min: "') + minor_graph + pynutil.insert('"')

        amount = (nonzero + pynini.closure(NEMO_ALL_DIGIT | COMMA)) @ cardinal.final_graph
        integer = pynutil.insert('integer_part: "') + amount + pynutil.insert('"')

        two_digits = (pynutil.delete(NEMO_ALL_ZERO) + nonzero) | (nonzero + NEMO_ALL_DIGIT)
        one_digit = ((nonzero - NEMO_DIGIT) + pynutil.insert("೦")) | (
            (NEMO_DIGIT - NEMO_ALL_ZERO) + pynutil.insert("0")
        )
        paise = (two_digits | one_digit) @ cardinal.graph_without_leading_zeros
        fraction = pynutil.insert('fractional_part: "') + paise + pynutil.insert('"')

        major_minor = pynini.union(
            *[(pynini.accep(s) @ major) + insert_space + (pynutil.insert(s) @ minor) for s, _ in symbols]
        )

        minor_abbr = (pynini.project(minor_graph, "input") - pynini.project(major_graph, "input")).optimize()

        zero_fraction = pynini.closure(pynutil.delete(period + pynini.closure(NEMO_ALL_ZERO, 1)), 0, 1)

        major_only = major + insert_space + integer + zero_fraction
        major_and_minor = major_minor + insert_space + integer + pynutil.delete(period) + insert_space + fraction
        minor_only = (
            minor
            + pynini.closure(pynutil.delete(NEMO_ALL_ZERO), 0, 1)
            + pynutil.delete(period)
            + insert_space
            + fraction
        )
        abbr_only = (
            pynutil.insert('currency_min: "')
            + (minor_abbr @ minor_graph)
            + pynutil.insert('"')
            + insert_space
            + pynutil.insert('fractional_part: "')
            + amount
            + pynutil.insert('"')
        )

        long_fraction = (pynini.closure(NEMO_ALL_DIGIT, 3) - pynini.closure(NEMO_ALL_ZERO, 1)).optimize()

        decimal_fraction = (
            pynutil.insert('fractional_part: "') + (long_fraction @ cardinal.single_digits_graph) + pynutil.insert('"')
        )
        dot_decimal = major + pynutil.delete(period) + insert_space + decimal_fraction
        major_decimal = major + insert_space + integer + pynutil.delete(period) + insert_space + decimal_fraction 

        optional_graph_negative = pynini.closure(pynutil.insert('negative: "') + pynini.cross(MINUS, 'true" '), 0, 1)                                                              

        graph = major_only | major_and_minor | minor_only | abbr_only | major_decimal | dot_decimal
        self.fst = self.add_tokens(optional_graph_negative + graph).optimize()
