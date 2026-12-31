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
    NEMO_DIGIT,
    NEMO_KN_DIGIT,
    NEMO_KN_LETTER,
    NEMO_NOT_SPACE,
    NEMO_SIGMA,
    NEMO_SPACE,
    GraphFst,
    delete_extra_space,
    delete_required_space,
    insert_field,
    insert_space,
    integer_to_kannada,
)
from nemo_text_processing.inverse_text_normalization.kn.utils import get_abs_path, load_labels


class ContextFst(GraphFst):
    """
    Finite state transducer for readings that only a neighboring word can decide, e.g.
        ಎರಡು ಗಂಟೆ ಹತ್ತು ನಿಮಿಷ ಪ್ರಯಾಣ -> ೨ ಗಂಟೆ ೧೦ ನಿಮಿಷ ಪ್ರಯಾಣ, a duration and not the clock time ೨:೧೦
        ಬೆಳಿಗ್ಗೆ ಹತ್ತು ಗಂಟೆ ಮೂವತ್ತು ನಿಮಿಷ ಪ್ರಯಾಣ -> ಬೆಳಿಗ್ಗೆ ೧೦:೩೦ ಪ್ರಯಾಣ, as the part of the day makes it a clock time
        ಐದು ಪೌಂಡ್ ತೂಕ -> ೫ lb ತೂಕ, a weight and not the amount £೫
        ಮೂರನೇ ಎರಡು ಭಾಗ -> ೨/೩ ಭಾಗ, but "ಮೂರನೇ ಎರಡು ದಿನ" is not a fraction
        ವಾರ್ಡ್ ಹತ್ತರಲ್ಲಿ ಐದು ಮನೆ -> ವಾರ್ಡ್ ೧೦ರಲ್ಲಿ ೫ ಮನೆ, not the fraction ೫/೧೦
        ರಾತ್ರಿ ಒಂದೂವರೆ ಮಾತ್ರೆ -> ರಾತ್ರಿ ೧ ೧/೨ ಮಾತ್ರೆ, not the time ೧:೩೦
        ನೂರ ಇಪ್ಪತ್ತೈದಾಗಿದೆ -> ೧೨೫ ಆಗಿದೆ, a number joined to a verb
        ಎರಡು ಮೂರು ಸಾವಿರ, "two or three thousand", ನಾಲ್ಕೈದು ಸಾವಿರ, and ೨೫ ಸಾವಿರ, already written, are left alone

    The output is a sequence of ordinary cardinal, measure and word tokens, without the outer "tokens { }":
        cardinal { integer: "೨" } } tokens { name: "ಗಂಟೆ" } tokens { cardinal { integer: "೧೦" } } tokens { name: "ನಿಮಿಷ" }
    It costs less than the clock time or money followed by a word, because it takes in that word too.

    Args:
        cardinal: CardinalFst
        fraction: FractionFst
        measure: MeasureFst
        time: TimeFst
    """

    def __init__(self, cardinal: GraphFst, fraction: GraphFst, measure: GraphFst, time: GraphFst):
        super().__init__(name="context", kind="classify")

        def word(graph: pynini.FstLike) -> pynini.FstLike:
            return insert_field("name", graph)

        def listed(name: str) -> pynini.FstLike:
            return word(pynini.string_file(get_abs_path(f"data/context/{name}.tsv")).project("input"))

        next_token = pynutil.insert(" }") + delete_extra_space + pynutil.insert("tokens { ")
        number = pynutil.insert("cardinal { ") + insert_field("integer", cardinal.graph_no_exception)
        number += pynutil.insert(" }")

        hour, minute = word(pynini.accep("ಗಂಟೆ")), word(pynini.accep("ನಿಮಿಷ"))
        seconds_plural = word("ಸೆಕೆಂಡ" + pynini.closure(NEMO_KN_LETTER) + "ಗಳ" + pynini.closure(NEMO_KN_LETTER))
        duration = (number + next_token + hour + next_token + number + next_token) + (
            listed("minutes_plural")
            | minute + next_token + listed("after_duration")
            | minute + next_token + number + next_token + seconds_plural
        )

        clock_time = pynutil.insert("time { ") + time.graph_spoken_in_day_part + pynutil.insert(" }")
        clock_time += next_token + listed("after_clock_time")

        pounds = pynutil.delete(pynini.union("ಪೌಂಡ್", "ಪೌಂಡ್‌ಗಳು", "ಪೌಂಡ್‌ಗಳ"))
        weight = pynutil.insert("measure { ") + measure.value + delete_required_space + insert_space
        weight += pounds + pynutil.insert('units: "lb" }')
        weight = weight + next_token + listed("after_weight") | listed("before_weight") + next_token + weight

        part = (
            pynutil.insert("fraction { ")
            + pynini.union(*fraction.nths_with_part)
            + pynutil.insert(" }")
            + next_token
            + listed("after_fraction")
        )

        numbered = listed("before_numbered") + next_token + pynutil.insert("cardinal { ")
        numbered += insert_field("integer", cardinal.graph_stem) + insert_space
        numbered += insert_field("morphosyntactic_features", pynini.accep("ರಲ್ಲಿ")) + pynutil.insert(" }")

        halves = pynutil.insert("fraction { ") + fraction.graph_lengthened + pynutil.insert(" }")
        halves += next_token + (listed("after_half") | hour + next_token + listed("after_duration"))

        # The unit is taken in as well, or else "೫ ಸಾವಿರ ರೂಪಾಯಿ" would become ೫ ₹೧೦೦೦
        written = pynini.closure(NEMO_KN_DIGIT | NEMO_DIGIT, 1)
        written += pynini.closure(pynini.union(".", ",", "-") + pynini.closure(NEMO_KN_DIGIT | NEMO_DIGIT, 1))

        def spoken(number: pynini.FstLike) -> pynini.FstLike:
            return pynini.project(cardinal.graph_two_digit @ number, "input").rmepsilon()

        # Two numbers that are close: "two or three", "ten or fifteen", also ಐದು ಐದು, "five each"
        two_or_three = pynini.Fst()
        for first in range(1, 100):
            close = [n for n in range(first, 100) if n - first <= 3 or n - first <= 10 and n % 5 == first % 5 == 0]
            second = pynini.union(*[integer_to_kannada(n) for n in close])
            two_or_three |= word(spoken(integer_to_kannada(first))) + next_token + word(spoken(second))
        # ಎರಡೂವರೆ ಮೂರು ಸಾವಿರ and ಎರಡು ಎರಡೂವರೆ ಸಾವಿರ
        half = pynini.project(cardinal.graph_with_lengthened_ending, "input").rmepsilon() + "ವರೆ"
        any_number = spoken(NEMO_KN_DIGIT ** (1, 2)) @ pynini.closure(NEMO_NOT_SPACE, 1)
        two_or_three |= word(half) + next_token + word(any_number) | word(any_number) + next_token + word(half)
        # ಎರಡು-ಮೂರು ಸಾವಿರ, and ಒಂದು ಲಕ್ಷ ಇಪ್ಪತ್ತು ಮೂವತ್ತು ಸಾವಿರ, "a lakh and twenty or thirty thousand"
        two_or_three |= word(any_number + "-" + any_number)
        larger_scale = word(pynini.union("ಲಕ್ಷ", "ಲಕ್ಷದ", "ಕೋಟಿ", "ಕೋಟಿಯ"))
        two_or_three = pynini.closure(word(any_number) + next_token + larger_scale + next_token, 0, 1) + two_or_three
        markers = pynini.union(*[scale for _, scale in load_labels(get_abs_path("data/numbers/scale_markers.tsv"))])
        markers |= cardinal.scales_with_ending
        # "ಮೂರು ನಾಲ್ಕು ಸಾವಿರದ ಐನೂರು" goes on, so it is not "three or four thousand"
        scale = pynini.difference(markers, cardinal.linking_scales | "ನೂರ")
        currency = pynini.string_file(get_abs_path("data/money/currency_major.tsv")).project("output")
        # units of several words are not needed here
        units = pynini.string_file(get_abs_path("data/measure/units.tsv")).project("output")
        unit = (currency | units) @ pynini.closure(NEMO_NOT_SPACE, 1)
        unscaled = pynini.union(
            word(written) + pynini.closure(next_token + word(markers), 1, 2),
            pynutil.add_weight(two_or_three, 0.1) + pynini.closure(next_token + word(scale), 1, 2),
            pynutil.add_weight(two_or_three, 0.1) + next_token + word(unit),
        )
        # ನಾಲ್ಕೈದು ಸಾವಿರ, "four or five thousand", ಹತ್ತಾರು ಸಾವಿರ, "tens of thousands"
        unscaled |= listed("vague_numbers") + pynini.closure(next_token + word(scale), 1, 2)
        # ಕೋಟಿ ಕೋಟಿ, "crores and crores"
        unscaled |= pynini.union(*[word(scale) + next_token + word(scale) for scale in ("ಲಕ್ಷ", "ಕೋಟಿ")])
        unscaled += pynini.closure(next_token + word(unit), 0, 1)

        # ನೂರ ಇಪ್ಪತ್ತೈದಾಗಿದೆ -> ೧೨೫ ಆಗಿದೆ. A number of one word stays with its verb, as ಒಂದಾಗಿದೆ is also "has united"
        several_words = (NEMO_SIGMA + NEMO_SPACE + NEMO_SIGMA) @ cardinal.graph_stem
        verb = pynini.string_file(get_abs_path("data/context/joined_verbs.tsv")) + pynini.closure(NEMO_KN_LETTER)
        with_verb = pynutil.insert("cardinal { ") + insert_field("integer", several_words) + pynutil.insert(" }")
        with_verb += pynutil.insert(" } tokens { ") + word(verb)
        # ನೂರ ಇಪ್ಪತ್ತೈದೇ, "only 125", and ನೂರ ಇಪ್ಪತ್ತೈದೂ, "all 125", cannot be written with digits
        any_word = word(pynini.closure(NEMO_NOT_SPACE, 1))
        emphasized = pynini.project(several_words, "input") + pynini.union("ೇ", "ೂ")
        emphasized = emphasized.optimize() @ (any_word + pynini.closure(next_token + any_word, 1))

        self.fst = pynini.union(
            duration, clock_time, weight, part, numbered, halves, unscaled, with_verb, emphasized
        ).optimize()
