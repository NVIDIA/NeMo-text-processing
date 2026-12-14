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

from nemo_text_processing.text_normalization.ta.graph_utils import (
    ABSORB,
    COMMA,
    JOIN,
    MINUS,
    NEMO_ALL_DIGIT,
    NEMO_ALL_ZERO,
    NEMO_CHAR,
    NEMO_SIGMA,
    NEMO_WHITE_SPACE,
    SLASH,
    STEM_END,
    GraphFst,
    delete_space,
    insert_space,
)
from nemo_text_processing.text_normalization.ta.utils import get_abs_path


class FractionFst(GraphFst):
    """
    Finite state transducer for classifying fractions. The tagger stores the numerator and the denominator
    (with the -இல் ending) in written order; the verbalizer speaks the denominator first.
        e.g. "௫/௬"   -> fraction { numerator: "ஐந்து" denominator: "ஆறில்" }
        e.g. "௩/௪"   -> fraction { special: "முக்கால்" }
        e.g. "௨ ௧/௪" -> fraction { special: "இரண்டே கால்" }
        e.g. "௯௭/௦"  -> fraction { numerator: "தொண்ணூற்றேழு" zero_denominator: "சுழியம்" }

    Args:
        cardinal: CardinalFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, cardinal: GraphFst, deterministic: bool = True):
        super().__init__(name="fraction", kind="classify", deterministic=deterministic)

        digits = pynini.closure(NEMO_ALL_DIGIT, 1).optimize()
        nonzero = pynini.difference(NEMO_ALL_DIGIT, NEMO_ALL_ZERO).optimize()
        with_commas = pynini.closure(NEMO_ALL_DIGIT | pynini.accep(COMMA))

        valid_number = (NEMO_ALL_ZERO | nonzero + with_commas).optimize()
        valid_denominator = (nonzero + with_commas).optimize()

        number = pynini.compose(valid_number, cardinal.final_graph).optimize()
        zero_number = pynini.compose(NEMO_ALL_ZERO, cardinal.final_graph).optimize()

        # denominator with the locative ending (-இல்)
        locative_rules = pynini.string_file(get_abs_path("data/fraction/locative.tsv"))
        locative = pynini.cdrewrite(locative_rules, "", "[EOS]", NEMO_SIGMA).optimize()
        denominator_number = pynini.compose(pynini.compose(valid_denominator, cardinal.final_graph), locative)

        optional_sign = pynini.closure(pynutil.insert("negative: ") + pynini.cross(MINUS, '"true" '), 0, 1)

        integer_field = pynutil.insert('integer_part: "') + number + pynutil.insert('"')
        numerator_field = pynutil.insert('numerator: "') + number + pynutil.insert('"')
        denominator_field = pynutil.insert('denominator: "') + denominator_number.optimize() + pynutil.insert('"')
        zero_field = pynutil.insert('zero_denominator: "') + zero_number + pynutil.insert('"')

        slash = delete_space + pynutil.delete(SLASH) + delete_space
        slash_in = pynini.closure(NEMO_WHITE_SPACE) + pynini.accep(SLASH) + pynini.closure(NEMO_WHITE_SPACE)
        separator_in = pynini.closure(NEMO_WHITE_SPACE, 1)
        delete_separator = pynutil.delete(separator_in)

        # "n / d" with optional spaces around the slash, normalized to "n/d"
        normalize = digits + delete_space + pynini.accep(SLASH) + delete_space + digits

        # special fractions (அரை, கால், முக்கால்)
        special = pynini.string_file(get_abs_path("data/fraction/special.tsv"))
        special_text = pynini.compose(normalize, special).optimize()
        special_field = pynutil.insert('special: "') + special_text + pynutil.insert('"')

        # fused stem: the digit word from digit.tsv without its final ு (ஒன்று -> ஒன்ற)
        digit = pynini.string_file(get_abs_path("data/numbers/digit.tsv"))
        drop_end = pynini.cdrewrite(pynutil.delete(STEM_END), "", "[EOS]", NEMO_SIGMA)
        fused_stem = pynini.compose(digit, drop_end).optimize()

        # fused tail derived from the special word: அரை -> ரை, கால் -> ே கால், முக்கால் -> ே முக்கால்
        starts_with_absorb = pynini.accep(ABSORB) + pynini.closure(NEMO_CHAR)
        other_word = pynini.difference(pynini.closure(NEMO_CHAR, 1), starts_with_absorb).optimize()
        tail_rule = (pynutil.delete(ABSORB) + pynini.closure(NEMO_CHAR)) | (
            pynutil.insert(JOIN) + insert_space + other_word
        )
        fused_tail = pynini.compose(special_text, tail_rule).optimize()

        fused_graph = pynutil.insert('special: "') + fused_stem + delete_separator + fused_tail + pynutil.insert('"')

        regular = numerator_field + slash + insert_space + denominator_field
        zero_fraction = numerator_field + slash + insert_space + zero_field

        if deterministic:
            # 1/2, 1/4, 3/4 are always read with their special words
            regular_in = pynini.difference(
                valid_number + slash_in + valid_denominator, pynini.project(special_text, "input")
            ).optimize()
            regular = pynini.compose(regular_in, regular).optimize()

        mixed_regular = integer_field + delete_separator + insert_space + regular
        mixed_special = integer_field + delete_separator + insert_space + special_field

        if deterministic:
            # a single-digit whole part with a special fraction is fused into one word
            mixed_special_in = pynini.difference(
                valid_number + separator_in + pynini.project(special_text, "input"),
                pynini.project(fused_graph, "input"),
            ).optimize()
            mixed_special = pynini.compose(mixed_special_in, mixed_special).optimize()

        final_graph = optional_sign + pynini.union(
            regular, zero_fraction, special_field, mixed_regular, mixed_special, fused_graph
        )
        self.fst = self.add_tokens(final_graph).optimize()
