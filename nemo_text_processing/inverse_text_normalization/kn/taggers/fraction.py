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


class FractionFst(GraphFst):
    """
    Finite state transducer for classifying Kannada fractions, e.g.
        ಐದರಲ್ಲಿ ಮೂರು -> fraction { numerator: "೩" denominator: "೫" }
        ಮೂರನೇ ಒಂದು -> fraction { denominator: "೩" numerator: "೧" }
        ಎಂಟೂವರೆ -> fraction { integer_part: "೮" numerator: "೧" denominator: "೨" }

    "ಐದರಲ್ಲಿ ಮೂರು" names the denominator first ("in five, three"), so the tagger emits the denominator first as well.
    ಅರ್ಧ and ಕಾಲು alone stay words: "ಅರ್ಧ ಗಂಟೆ" is half an hour and ಕಾಲು is also a leg.

    Args:
        cardinal: CardinalFst
    """

    def __init__(self, cardinal: GraphFst):
        super().__init__(name="fraction", kind="classify")

        def load(name: str) -> pynini.FstLike:
            return pynini.string_file(get_abs_path(f"data/fraction/{name}.tsv"))

        number = cardinal.graph_no_exception
        # ೧/೨ -> numerator: "೧" denominator: "೨"
        as_fields = (
            insert_field("numerator", NEMO_KN_DIGIT)
            + pynini.cross("/", " ")
            + insert_field("denominator", NEMO_KN_DIGIT)
        )

        # Four digits before ರಲ್ಲಿ are nearly always a year: "ಎರಡು ಸಾವಿರದ ಹತ್ತರಲ್ಲಿ ಮೂರು ಜನ" is "in 2010 three people"
        denominator = cardinal.graph_stem @ pynini.closure(NEMO_KN_DIGIT, 1, 3)
        locative = (
            insert_field("denominator", denominator)
            + pynutil.delete(load("locative").project("input"))
            + delete_required_space
            + insert_space
            + insert_field("numerator", number)
        )
        by = (
            insert_field("numerator", number)
            + delete_required_space
            + pynutil.delete(load("connectors").project("input"))
            + delete_required_space
            + insert_space
            + insert_field("denominator", number)
        )
        # "೨೦೧೦ರಲ್ಲಿ ಐದು" must win over "೨೦೦೦" followed by "೫/೧೦"
        proper = pynutil.add_weight(locative, 0.05) | by

        # ಮೂರನೇ ಒಂದು ಭಾಗ -> ೧/೩ ಭಾಗ, ಮೂರನೇ ಎರಡರಷ್ಟು -> ೨/೩ರಷ್ಟು. Only proper fractions up to tenths, as an ordinal
        # followed by a number is not a fraction in general
        ordinal_suffix = pynutil.delete(load("ordinal_suffixes").project("input"))
        endings = pynini.string_file(get_abs_path("data/numbers/case_endings.tsv")).project("input")
        ending = insert_space + insert_field("morphosyntactic_features", endings)
        nths = []
        for i in range(3, 11):
            smaller = pynini.union(*[integer_to_kannada(j) for j in range(1, i)])
            nths.append(
                insert_field("denominator", cardinal.graph_stem @ integer_to_kannada(i))
                + ordinal_suffix
                + delete_required_space
                + insert_space
                + (
                    insert_field("numerator", cardinal.graph_two_digit @ smaller)
                    | insert_field("numerator", cardinal.graph_stem @ smaller) + ending
                )
            )
        nth = pynutil.add_weight(pynini.union(*nths), 0.05)

        integer = insert_field("integer_part", number) + insert_space
        connector = delete_required_space + pynutil.delete(load("mixed_connectors").project("input"))
        mixed = integer + connector + delete_required_space + (proper | load("after_connector") @ as_fields)

        # ಎಂಟೂವರೆ, ಎಂಟೂಕಾಲು
        self.quarters = (load("quarters") @ as_fields).optimize()
        lengthened = insert_field("integer_part", cardinal.graph_with_lengthened_ending) + insert_space + self.quarters

        standalone = load("standalone") @ as_fields
        self.graph = pynini.union(proper, nth, mixed, lengthened, standalone).optimize()
        self.fst = self.add_tokens(cardinal.optional_minus + self.graph).optimize()
