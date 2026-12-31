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
    NEMO_NOT_SPACE,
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
        ಐದು ಪೌಂಡ್ ತೂಕ -> ೫ lb ತೂಕ, a weight and not the amount £೫
        ಮೂರನೇ ಎರಡು ಭಾಗ -> ೨/೩ ಭಾಗ, but "ಮೂರನೇ ಎರಡು ದಿನ" is not a fraction
        ಎರಡು ಮೂರು ಸಾವಿರ, "two or three thousand", and ೨೫ ಸಾವಿರ, already written, are left alone

    The output is a sequence of ordinary cardinal, measure and word tokens, without the outer "tokens { }":
        cardinal { integer: "೨" } } tokens { name: "ಗಂಟೆ" } tokens { cardinal { integer: "೧೦" } } tokens { name: "ನಿಮಿಷ" }
    It costs less than the clock time or money followed by a word, because it takes in that word too.

    Args:
        cardinal: CardinalFst
        fraction: FractionFst
        measure: MeasureFst
    """

    def __init__(self, cardinal: GraphFst, fraction: GraphFst, measure: GraphFst):
        super().__init__(name="context", kind="classify")

        def word(graph: pynini.FstLike) -> pynini.FstLike:
            return insert_field("name", graph)

        def listed(name: str) -> pynini.FstLike:
            return word(pynini.string_file(get_abs_path(f"data/context/{name}.tsv")).project("input"))

        next_token = pynutil.insert(" }") + delete_extra_space + pynutil.insert("tokens { ")
        number = pynutil.insert("cardinal { ") + insert_field("integer", cardinal.graph_no_exception)
        number += pynutil.insert(" }")

        hours = number + next_token + word(pynini.accep("ಗಂಟೆ")) + next_token + number + next_token
        duration = hours + (
            listed("minutes_plural") | word(pynini.accep("ನಿಮಿಷ")) + next_token + listed("after_duration")
        )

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

        # The unit is taken in as well, or else "೫ ಸಾವಿರ ರೂಪಾಯಿ" would become ೫ ₹೧೦೦೦
        written = pynini.closure(NEMO_KN_DIGIT | NEMO_DIGIT, 1)
        written += pynini.closure(pynini.union(".", ",") + pynini.closure(NEMO_KN_DIGIT | NEMO_DIGIT, 1))
        spoken = [pynini.project(cardinal.graph_digit @ integer_to_kannada(i), "input") for i in range(1, 10)]
        two_or_three = pynini.union(*[word(a) + next_token + word(b) for a, b in zip(spoken, spoken[1:])])
        scale = pynini.union(*[scale for _, scale in load_labels(get_abs_path("data/numbers/scale_markers.tsv"))])
        currency = pynini.string_file(get_abs_path("data/money/currency_major.tsv")).project("output")
        # units of several words are not needed here
        units = pynini.string_file(get_abs_path("data/measure/units.tsv")).project("output")
        unit = (currency | units) @ pynini.closure(NEMO_NOT_SPACE, 1)
        unscaled = (word(written) | two_or_three) + pynini.closure(next_token + word(scale), 1, 2)
        unscaled += pynini.closure(next_token + word(unit), 0, 1)

        self.fst = pynini.union(duration, weight, part, unscaled).optimize()
