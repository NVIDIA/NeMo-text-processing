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

    Without a cue only the lengths of an Indian mobile number (10, first digit 6 to 9), a landline (11, first digit 0)
    and a PIN code (6, first digit not 0) are joined, so that counting aloud is left alone.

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
        landline = zero + NEMO_KN_DIGIT**10
        # counting from one to six is not a PIN code
        pin_code = pynini.difference(pynini.difference(NEMO_KN_DIGIT, zero) + NEMO_KN_DIGIT**5, "೧೨೩೪೫೬")

        # ೯೮ ೪೫ ... in pairs is common for mobile numbers
        mobile_number = insert_field("number_part", sequence(pairs, mobile))
        number = mobile_number | insert_field("number_part", sequence(single, landline | pin_code))

        plus = pynini.cross(load("plus").project("input"), "+") + delete_required_space
        country_code = insert_field("country_code", plus + sequence(single, NEMO_KN_DIGIT ** (1, 3)))
        international = country_code + delete_required_space + insert_space + mobile_number

        cue = insert_field("extension", convert_space(load("cues").project("input")))
        with_cue = (
            cue
            + delete_required_space
            + insert_space
            + (insert_field("number_part", sequence(single, NEMO_KN_DIGIT ** (3, 16))) | mobile_number | international)
        )

        self.fst = self.add_tokens(number | international | with_cue).optimize()
