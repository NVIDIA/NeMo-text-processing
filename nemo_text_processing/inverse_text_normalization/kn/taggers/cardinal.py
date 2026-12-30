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
    INPUT_LOWER_CASED,
    MINUS,
    NEMO_KN_DIGIT,
    NEMO_SIGMA,
    GraphFst,
    delete_required_space,
    delete_space,
    insert_field,
    insert_space,
)
from nemo_text_processing.inverse_text_normalization.kn.utils import get_abs_path, load_labels

ZERO = "೦"


def _load_inverted_tsv(rel_path: str) -> pynini.FstLike:
    return pynini.string_file(get_abs_path(rel_path)).invert().optimize()


class CardinalFst(GraphFst):
    """
    Finite state transducer for classifying Kannada cardinals, e.g.
        ಮೈನಸ್ ನೂರ ಇಪ್ಪತ್ತಮೂರು -> cardinal { negative: "-" integer: "೧೨೩" }
        ಒಂದೂವರೆ ಲಕ್ಷ -> cardinal { integer: "೧೫೦೦೦೦" }
        ಹತ್ತರಲ್ಲಿ -> cardinal { integer: "೧೦" morphosyntactic_features: "ರಲ್ಲಿ" }

    Every scale is built at a fixed width (crore multiplier, 2 digits of lakh, 2 of thousand, 3 of hundred),
    and leading zeros are removed at the end. A missing scale therefore always contributes its zeros.

    Args:
        input_case: accepting either "lower_cased" or "cased" input. Kannada has no letter case.
    """

    def __init__(self, input_case: str = INPUT_LOWER_CASED):
        super().__init__(name="cardinal", kind="classify")
        self.input_case = input_case

        scale_markers = load_labels(get_abs_path("data/numbers/scale_markers.tsv"))

        def delete_scale(name: str) -> pynini.FstLike:
            return pynutil.delete(pynini.union(*[word for key, word in scale_markers if key == name]))

        variants = pynini.string_file(get_abs_path("data/numbers/spelling_variants.tsv")).invert()
        accept_variants = pynini.cdrewrite(variants, "", "", NEMO_SIGMA, mode="opt").optimize()

        self.graph_zero = _load_inverted_tsv("data/numbers/zero.tsv")
        self.graph_digit = _load_inverted_tsv("data/numbers/digit.tsv")
        self.graph_teens_and_ties = (
            accept_variants @ _load_inverted_tsv("data/numbers/teens_and_ties.tsv")
        ).optimize()
        self.graph_two_digit = (self.graph_teens_and_ties | self.graph_digit).optimize()
        two_digit_padded = (self.graph_teens_and_ties | pynutil.insert(ZERO) + self.graph_digit).optimize()

        # ನೂರ, ಇನ್ನೂರು, ಐನೂರ ... or the spelled out ಐದು ನೂರು
        hundred_digit = (
            _load_inverted_tsv("data/numbers/hundred.tsv") + pynini.closure(pynutil.delete("ು"), 0, 1)
            | self.graph_digit + delete_space + delete_scale("hundred")
        ).optimize()
        hundred = hundred_digit + (delete_space + two_digit_padded | pynutil.insert(ZERO * 2))
        hundred_padded = (hundred | pynutil.insert(ZERO) + two_digit_padded).optimize()

        def scale_slot(name: str) -> pynini.FstLike:
            """Two digits of a scale. A bare scale word stands for one of it: ಸಾವಿರದ ಐನೂರು -> ೧೫೦೦"""
            multiplier = two_digit_padded + delete_space | pynutil.insert(ZERO + "೧")
            return (multiplier + delete_scale(name)).optimize()

        after_thousand = delete_required_space + hundred_padded | pynutil.insert(ZERO * 3)
        thousands = scale_slot("thousand") + after_thousand
        after_lakh = delete_required_space + thousands | pynutil.insert(ZERO * 2) + after_thousand

        # ಹತ್ತೊಂಬತ್ತು ನೂರು ಹನ್ನೆರಡು -> ೧೯೧೨
        teen_hundreds = (
            self.graph_teens_and_ties
            + delete_space
            + delete_scale("hundred")
            + (delete_space + two_digit_padded | pynutil.insert(ZERO * 2))
        )
        # ನೂರ ಇಪ್ಪತ್ತು ಸಾವಿರ -> ೧೨೦೦೦೦
        hundred_thousands = hundred + delete_space + delete_scale("thousand") + after_thousand

        below_crore = pynini.union(
            scale_slot("lakh") + after_lakh,
            pynutil.insert(ZERO * 2) + thousands,
            pynutil.insert(ZERO * 4) + hundred_padded,
            pynutil.insert(ZERO * 3) + pynutil.add_weight(teen_hundreds, 0.01),
            pynutil.insert(ZERO) + pynutil.add_weight(hundred_thousands, 0.01),
        ).optimize()

        crore_multiplier = below_crore + delete_space | pynutil.insert("೧")
        crores = (
            crore_multiplier
            + delete_scale("crore")
            + (delete_required_space + below_crore | pynutil.insert(ZERO * 7))
        )

        strip_leading_zeros = pynutil.delete(pynini.closure(ZERO)) + (
            pynini.difference(NEMO_KN_DIGIT, ZERO) + pynini.closure(NEMO_KN_DIGIT)
        )
        integer = ((below_crore | crores) @ strip_leading_zeros).optimize()

        # ಎರಡೂವರೆ -> ೨೫೦, i.e. the number in hundredths. The final ಉ of the number is lengthened, or it stands apart.
        quarters = _load_inverted_tsv("data/numbers/quarters.tsv")
        lengthened = pynini.closure(NEMO_SIGMA) + pynini.cross("ೂ", "ು")
        self.graph_with_lengthened_ending = (lengthened @ self.graph_two_digit).optimize()
        in_hundredths = (
            self.graph_with_lengthened_ending + delete_space + quarters
            | self.graph_two_digit + delete_required_space + quarters
        ).optimize()
        scaled_quarters = pynini.union(
            *[
                in_hundredths + delete_space + delete_scale(name) + pynutil.insert(ZERO * zeros)
                for name, zeros in (("hundred", 0), ("thousand", 1), ("lakh", 3), ("crore", 5))
            ]
        )

        # numbers that are already written with digits stay as they are
        written_digits = pynutil.add_weight(pynini.closure(NEMO_KN_DIGIT, 1), 20.0)

        # integers of one or more, without zero
        self.graph_positive = (integer | pynutil.add_weight(scaled_quarters, 0.01)).optimize()
        self.graph_no_exception = (self.graph_positive | self.graph_zero | written_digits).optimize()

        # ಒಂದು, ಎರಡು, ಮೂರು on their own are more often words than numbers
        self.exceptions = pynini.string_file(get_abs_path("data/numbers/labels_exception.tsv")).project("input")
        self.graph = (
            pynini.difference(pynini.project(self.graph_no_exception, "input").rmepsilon(), self.exceptions).optimize()
            @ self.graph_no_exception
        ).optimize()

        # Case endings replace the final ಉ: ಹತ್ತು + ಅಲ್ಲಿ -> ಹತ್ತರಲ್ಲಿ, written ೧೦ರಲ್ಲಿ
        self.graph_stem = ((NEMO_SIGMA + pynutil.insert("ು")) @ self.graph_positive).optimize()
        case_endings = pynini.string_file(get_abs_path("data/numbers/case_endings.tsv")).project("input")
        words = pynini.union("೧", "೨", "೩")
        inflected = (
            insert_field("integer", self.graph_stem @ pynini.difference(pynini.closure(NEMO_KN_DIGIT, 1), words))
            + insert_space
            + insert_field("morphosyntactic_features", case_endings)
        )

        negative = pynutil.insert('negative: "-" ') + pynutil.delete(MINUS) + delete_required_space
        self.optional_minus = pynini.closure(negative, 0, 1)
        plain = insert_field("integer", self.graph)
        negative_plain = negative + insert_field("integer", self.graph_no_exception)
        self.fst = self.add_tokens(plain | negative_plain | inflected).optimize()
