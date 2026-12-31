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
    NEMO_CHAR,
    NEMO_KN_DIGIT,
    NEMO_SPACE,
    GraphFst,
    convert_space,
    delete_required_space,
    insert_field,
    insert_space,
)
from nemo_text_processing.inverse_text_normalization.kn.utils import get_abs_path, load_labels


class TelephoneFst(GraphFst):
    """
    Finite state transducer for classifying numbers that are read digit by digit, e.g.
        ಒಂಬತ್ತು ಎಂಟು ಡಬಲ್ ಏಳು ... -> telephone { number_part: "೯೮೭೭..." }
        ಪ್ಲಸ್ ಒಂಬತ್ತು ಒಂದು ಒಂಬತ್ತು ಎಂಟು ... -> telephone { country_code: "+೯೧" number_part: "೯೮..." }
        ಒಟಿಪಿ ನಾಲ್ಕು ಐದು ಆರು ಏಳು -> telephone { extension: "ಒಟಿಪಿ" number_part: "೪೫೬೭" }

    Without a cue a PIN code (6 digits, the first is not 0) and any longer run of digits is joined, except for counting
    aloud: ಒಂದು ಎರಡು ಮೂರು ... Joining runs of all lengths keeps an account number from being cut into a PIN code and a rest.

    Args:
        cardinal: CardinalFst
    """

    def __init__(self, cardinal: GraphFst):
        super().__init__(name="telephone", kind="classify")

        def load(name: str) -> pynini.FstLike:
            return pynini.string_file(get_abs_path(f"data/telephone/{name}.tsv"))

        digit = (cardinal.graph_digit | cardinal.graph_zero | load("digits_en").invert()).optimize()
        # ಡಬಲ್ ಐದು -> ೫೫
        spoken = [digit]
        for times, name in load_labels(get_abs_path("data/telephone/repeat.tsv")):
            repeated = pynini.union(
                *[pynini.cross(pynini.project(digit @ str(d), "input"), str(d) * int(times)) for d in "೦೧೨೩೪೫೬೭೮೯"]
            )
            spoken.append(pynutil.delete(name) + delete_required_space + repeated)
        single = pynini.union(*spoken).optimize()
        pairs = (single | cardinal.graph_teens_and_ties).optimize()

        def sequence(item: pynini.FstLike, pattern: pynini.FstLike) -> pynini.FstLike:
            return ((item + pynini.closure(delete_required_space + item)) @ pattern).optimize()

        zero = pynini.accep("೦")
        mobile = pynini.union("೬", "೭", "೮", "೯") + NEMO_KN_DIGIT**9
        pin_code = pynini.difference(NEMO_KN_DIGIT, zero) + NEMO_KN_DIGIT**5
        counting = [text[i:j] for text in ("೦೧೨೩೪೫೬೭೮೯", "೯೮೭೬೫೪೩೨೧೦") for i in range(5) for j in range(i + 6, 11)]
        # the ten digits from 9 to 0 are a valid mobile number
        counting.remove("೯೮೭೬೫೪೩೨೧೦")
        digit_run = pynini.difference(pin_code | NEMO_KN_DIGIT ** (7, 19), pynini.union(*counting))

        # ೯೮ ೪೫ ... in pairs is common for mobile numbers. But a row of numbers of two digits can also be marks, scores or
        # ages, so more than three of them need a cue. Without one, four pairs and two single digits are a mobile
        # number if the first is a pair or the pairs come last, and so is any row with ಡಬಲ್
        mobile_number = insert_field("number_part", sequence(pairs, mobile))
        two_digits = cardinal.graph_teens_and_ties.copy().project("input").rmepsilon()
        any_single = single.copy().project("input").rmepsilon()
        singles = pynini.closure(any_single + NEMO_SPACE)
        many_pairs = (singles + two_digits + NEMO_SPACE) ** 3 + singles + two_digits + pynini.closure(NEMO_CHAR)
        pairs_last = singles + two_digits + (NEMO_SPACE + two_digits) ** 3
        pair_first = two_digits + (NEMO_SPACE + singles + two_digits) ** 3 + pynini.closure(NEMO_SPACE + any_single)
        repeats = pynini.union(*[name for _, name in load_labels(get_abs_path("data/telephone/repeat.tsv"))])
        with_repeat = pynini.closure(NEMO_CHAR) + repeats + pynini.closure(NEMO_CHAR)
        five_pairs = two_digits + (NEMO_SPACE + two_digits) ** 4
        without_cue = pynini.difference((pairs_last | pair_first).optimize(), five_pairs.optimize()) | with_repeat
        many_pairs = pynini.difference(many_pairs.optimize(), without_cue.optimize())
        few_pairs = pynini.difference(pynini.closure(NEMO_CHAR), many_pairs.optimize()).optimize()
        number = few_pairs @ mobile_number | insert_field("number_part", sequence(single, digit_run))

        plus = pynini.cross(load("plus").project("input"), "+") + delete_required_space
        country_code = insert_field("country_code", plus + sequence(single, NEMO_KN_DIGIT ** (1, 3)))
        international = country_code + delete_required_space + insert_space + mobile_number

        def after(cues: pynini.FstLike, graph: pynini.FstLike) -> pynini.FstLike:
            return insert_field("extension", convert_space(cues)) + delete_required_space + insert_space + graph

        cues = load("cues").project("input")
        # ಆಧಾರ್ is also an ID card: "ಆಧಾರ್ ಎರಡು ಮೂರು ನಾಲ್ಕು ದಿನ ಬೇಕು"
        any_code = insert_field("number_part", sequence(single, NEMO_KN_DIGIT ** (3, 19)))
        long_code = insert_field("number_part", sequence(single, NEMO_KN_DIGIT ** (4, 19)))
        with_cue = pynini.union(
            after(pynini.difference(cues, "ಆಧಾರ್"), any_code),
            after(pynini.accep("ಆಧಾರ್"), long_code),
            after(cues | load("mobile_cues").project("input"), mobile_number | international),
        )

        self.fst = self.add_tokens(number | international | with_cue).optimize()
