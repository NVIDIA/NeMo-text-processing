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
        money: MoneyFst
        time: TimeFst
    """

    def __init__(self, cardinal: GraphFst, fraction: GraphFst, measure: GraphFst, money: GraphFst, time: GraphFst):
        super().__init__(name="context", kind="classify")

        def word(graph: pynini.FstLike) -> pynini.FstLike:
            return insert_field("name", graph)

        def listed(name: str) -> pynini.FstLike:
            return word(pynini.string_file(get_abs_path(f"data/context/{name}.tsv")).project("input"))

        # A mark after the last word stays with it
        marks = pynini.closure(pynini.union(",", ".", "?", "!", ";", ":"))

        def last(name: str) -> pynini.FstLike:
            return word(pynini.string_file(get_abs_path(f"data/context/{name}.tsv")).project("input") + marks)

        next_token = pynutil.insert(" }") + delete_extra_space + pynutil.insert("tokens { ")
        number = pynutil.insert("cardinal { ") + insert_field("integer", cardinal.graph_no_exception)
        number += pynutil.insert(" }")

        hour, minute = word(pynini.accep("ಗಂಟೆ")), word(pynini.accep("ನಿಮಿಷ"))
        seconds_plural = word("ಸೆಕೆಂಡ" + pynini.closure(NEMO_KN_LETTER) + "ಗಳ" + pynini.closure(NEMO_KN_LETTER))
        duration = (number + next_token + hour + next_token + number + next_token) + (
            last("minutes_plural")
            | minute + next_token + last("after_duration")
            | minute + next_token + number + next_token + seconds_plural
        )

        clock_time = pynutil.insert("time { ") + time.graph_spoken_in_day_part + pynutil.insert(" }")
        clock_time += next_token + last("after_clock_time")

        pounds = pynutil.delete(pynini.union("ಪೌಂಡ್", "ಪೌಂಡ್‌ಗಳು", "ಪೌಂಡ್‌ಗಳ"))
        weight = pynutil.insert("measure { ") + measure.value + delete_required_space + insert_space
        weight += pounds + pynutil.insert('units: "lb" }')
        weight = weight + next_token + last("after_weight") | listed("before_weight") + next_token + weight

        part = (
            pynutil.insert("fraction { ")
            + pynini.union(*fraction.nths_with_part)
            + pynutil.insert(" }")
            + next_token
            + last("after_fraction")
        )

        numbered = listed("before_numbered") + next_token + pynutil.insert("cardinal { ")
        numbered += insert_field("integer", cardinal.graph_stem) + insert_space
        numbered += insert_field("morphosyntactic_features", pynini.accep("ರಲ್ಲಿ")) + pynutil.insert(" }")

        halves = pynutil.insert("fraction { ") + fraction.graph_lengthened + pynutil.insert(" }")
        halves += next_token + (last("after_half") | hour + next_token + last("after_duration"))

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
        # The most usual ones. After a label and before a scale the others are separate numbers:
        # ವಾರ್ಡ್ ಇಪ್ಪತ್ತಮೂರು ಇಪ್ಪತ್ತೈದು ಸಾವಿರ ಮತ
        pairs = load_labels(get_abs_path("data/context/approximate_pairs.tsv"))
        usual_pair = pynini.union(*[word(spoken(a)) + next_token + word(spoken(b)) for a, b in pairs])
        # ಎರಡೂವರೆ ಮೂರು ಸಾವಿರ and ಎರಡು ಎರಡೂವರೆ ಸಾವಿರ
        lengthened = pynini.closure(NEMO_SIGMA) + pynini.cross("ು", "ೂ")
        for first in range(1, 99):
            lower, upper = spoken(integer_to_kannada(first)), spoken(integer_to_kannada(first + 1))
            half = pynini.project(lower @ lengthened, "output").rmepsilon() + "ವರೆ"
            two_or_three |= word(half) + next_token + word(upper) | word(lower) + next_token + word(half)
        # ಎರಡು-ಮೂರು ಸಾವಿರ, and ಒಂದು ಲಕ್ಷ ಇಪ್ಪತ್ತು ಮೂವತ್ತು ಸಾವಿರ, "a lakh and twenty or thirty thousand"
        any_number = spoken(NEMO_KN_DIGIT ** (1, 2)) @ pynini.closure(NEMO_NOT_SPACE, 1)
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
            pynutil.add_weight(usual_pair, 0.07) + pynini.closure(next_token + word(scale), 1, 2),
            pynutil.add_weight(two_or_three, 0.15) + pynini.closure(next_token + word(scale), 1, 2),
            pynutil.add_weight(two_or_three, 0.15) + next_token + word(unit),
        )
        # ನಾಲ್ಕೈದು ಸಾವಿರ, "four or five thousand", ಹತ್ತಾರು ಸಾವಿರ, "tens of thousands"
        unscaled |= listed("vague_numbers") + pynini.closure(next_token + word(scale), 1, 2)
        # ಕೋಟಿ ಕೋಟಿ, "crores and crores"
        unscaled |= pynini.union(*[word(scale) + next_token + word(scale) for scale in ("ಲಕ್ಷ", "ಕೋಟಿ")])
        unscaled += pynini.closure(next_token + word(unit), 0, 1)

        # But in "ವಾರ್ಡ್ ಐದು ಆರು ಕಿಲೋಮೀಟರ್ ದೂರ", 6 km, and in ಐದು ಆರು ಏಳು ಕಿಲೋಮೀಟರ್ they are separate
        single_word = pynini.closure(NEMO_NOT_SPACE, 1) @ cardinal.graph_two_digit
        integer = insert_field("integer", pynini.difference(NEMO_SIGMA, cardinal.exceptions) @ single_word)
        separate = pynutil.insert("cardinal { ") + integer + pynutil.insert(" }")
        separate |= word(pynini.intersect(cardinal.exceptions, pynini.project(single_word, "input").rmepsilon()))
        # This costs a bit more than the label as a plain word (100) without its number (1.1), so that any longer
        # number wins, but less than the label and "five or six kilometres". What follows is left to the other
        # grammars. Before a scale the usual "five or six thousand" wins, as in ಪ್ರತಿ ವಾರ್ಡ್ ಐದು ಆರು ಸಾವಿರ ಜನ,
        # "each ward has"
        several = pynutil.add_weight(listed("labels") + next_token + separate, 99.0)
        # The same balance for a row of numbers: "ನೂರ ಹತ್ತು ಇಪ್ಪತ್ತು ಐವತ್ತು ರೂಪಾಯಿ" starts with 110
        one_word = pynini.project(single_word, "input").rmepsilon() + NEMO_SPACE
        any_scale = pynini.union(*[scale for _, scale in load_labels(get_abs_path("data/numbers/scale_markers.tsv"))])
        after_number = pynini.difference(NEMO_SIGMA, any_scale + pynini.closure(NEMO_SPACE + NEMO_SIGMA, 0, 1))
        of_unit = pynutil.insert("measure { ") + measure.graph + pynutil.insert(" }") | money.fst
        amount = (one_word + after_number).optimize() @ of_unit
        separate += next_token
        long_number = (NEMO_SIGMA + NEMO_SPACE + NEMO_SIGMA) @ cardinal.graph
        long_number = pynutil.insert("cardinal { ") + insert_field("integer", long_number) + pynutil.insert(" }")
        first = separate | long_number + next_token
        several |= pynutil.add_weight(first + separate + amount, 1.2)
        several |= pynutil.add_weight(first + separate**2 + amount, 2.25)
        # ಮೂವತ್ತು ನಲವತ್ತು ಅಡಿ ಸೈಟ್, a site of 30 by 40 feet
        feet = (one_word + "ಅಡಿ").optimize() @ of_unit
        several |= pynutil.add_weight(separate + feet + next_token + last("after_dimensions"), 100.08)

        # ನೂರ ಇಪ್ಪತ್ತೈದಾಗಿದೆ -> ೧೨೫ ಆಗಿದೆ. A number of one word stays with its verb, as ಒಂದಾಗಿದೆ is also "has united"
        several_words = (NEMO_SIGMA + NEMO_SPACE + NEMO_SIGMA) @ cardinal.linked_stem @ cardinal.graph_stem
        verb = pynini.string_file(get_abs_path("data/context/joined_verbs.tsv")) + pynini.closure(NEMO_KN_LETTER)
        with_verb = pynutil.insert("cardinal { ") + insert_field("integer", several_words) + pynutil.insert(" }")
        with_verb += pynutil.insert(" } tokens { ") + word(verb)
        # ನೂರ ಇಪ್ಪತ್ತೈದೇ, "only 125", and ನೂರ ಇಪ್ಪತ್ತೈದೂ, "all 125", cannot be written with digits
        any_word = word(pynini.closure(NEMO_NOT_SPACE, 1))
        # but in ಐದು ಸಾವಿರ ಹದಿನೈದೇ ದಿನದಲ್ಲಿ, "5000 in only 15 days", they are two numbers
        two_numbers = NEMO_SIGMA + cardinal.plain_scale + NEMO_SPACE + pynini.closure(NEMO_NOT_SPACE, 1)
        emphasized = pynini.difference(pynini.project(several_words, "input").rmepsilon(), two_numbers)
        emphasized += pynini.union("ೇ", "ೂ")
        emphasized = emphasized.optimize() @ (any_word + pynini.closure(next_token + any_word, 1))

        self.fst = pynini.union(
            duration, clock_time, weight, part, numbered, halves, unscaled, several, with_verb, emphasized
        ).optimize()
