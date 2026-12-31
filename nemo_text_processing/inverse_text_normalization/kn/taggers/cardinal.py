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
    NEMO_KN_LETTER,
    NEMO_SIGMA,
    NEMO_SPACE,
    GraphFst,
    delete_required_space,
    delete_space,
    insert_field,
    insert_space,
)
from nemo_text_processing.inverse_text_normalization.kn.utils import get_abs_path, load_labels

ZERO = "೦"
# A scale without a multiplier (ಸಾವಿರದ ಐನೂರು -> ೧೫೦೦) is dearer than the few tokens around it, so that
# "ಎರಡು ಸಾವಿರ" is never split into ೨ and ೧೦೦೦, but cheaper than a plain word
BARE_SCALE_WEIGHT = 5.0


def _load_inverted_tsv(rel_path: str) -> pynini.FstLike:
    return pynini.string_file(get_abs_path(rel_path)).invert().optimize()


def _accept_ending(ending: str) -> pynini.FstLike:
    """
    An ending may have another vowel and may go on with a verb or more endings: ರಲ್ಲಿ also stands for ರಲ್ಲೇ and ರಲ್ಲಿದೆ.
    An ending with a single consonant, e.g. the genitive ರ, has to end the word.
    """
    beginning = ending.rstrip("ಾಿೀುೂೃೆೇೈೊೋೌ")
    return pynini.accep(ending) if len(beginning) == 1 else beginning + pynini.closure(NEMO_KN_LETTER)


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
        self.graph_digit = (accept_variants @ _load_inverted_tsv("data/numbers/digit.tsv")).optimize()
        self.graph_teens_and_ties = (
            accept_variants @ _load_inverted_tsv("data/numbers/teens_and_ties.tsv")
        ).optimize()
        # ಎಂಬತ್ತ ನಾಲ್ಕು, written apart
        tens_stem = (NEMO_SIGMA + pynutil.insert("ು")) @ self.graph_teens_and_ties
        tens = tens_stem @ (pynini.difference(NEMO_KN_DIGIT, pynini.union(ZERO, "೧")) + pynutil.delete(ZERO))
        self.graph_teens_and_ties |= tens + delete_required_space + self.graph_digit
        self.graph_teens_and_ties.optimize()

        self.graph_two_digit = (self.graph_teens_and_ties | self.graph_digit).optimize()
        two_digit_padded = (self.graph_teens_and_ties | pynutil.insert(ZERO) + self.graph_digit).optimize()

        # ನೂರ + ಐವತ್ತು is often written as one word, ನೂರೈವತ್ತು, and ನೂರ + ಅರವತ್ತು as ನೂರರವತ್ತು. Not with ಆ, as ನೂರಾರು and
        # ಸಾವಿರಾರು mean "hundreds of" and "thousands of"
        joining = pynini.string_file(get_abs_path("data/numbers/joining_vowels.tsv"))

        def joined(graph: pynini.FstLike) -> pynini.FstLike:
            return ((joining + pynini.closure(NEMO_SIGMA)) @ graph).optimize()

        # ನೂರ, ಇನ್ನೂರು, ಐನೂರ ... or the spelled out ಐದು ನೂರು
        hundred_stem = _load_inverted_tsv("data/numbers/hundred.tsv")
        hundred_digit = (
            hundred_stem + pynini.closure(pynutil.delete(pynini.union("ು", "ಾ")), 0, 1)
            | self.graph_digit + delete_space + delete_scale("hundred")
        ).optimize()
        hundred = (
            hundred_digit + (delete_space + two_digit_padded | pynutil.insert(ZERO * 2))
            | hundred_stem + joined(two_digit_padded)
            | self.graph_digit + delete_space + pynutil.delete("ನೂರ") + joined(two_digit_padded)
        )
        hundred_padded = (hundred | pynutil.insert(ZERO) + two_digit_padded).optimize()

        def scale_slot(name: str) -> pynini.FstLike:
            """Two digits of a scale. A bare scale word stands for one of it: ಸಾವಿರದ ಐನೂರು -> ೧೫೦೦"""
            multiplier = two_digit_padded + delete_space | pynutil.insert(ZERO + "೧", weight=BARE_SCALE_WEIGHT)
            return (multiplier + delete_scale(name)).optimize()

        after_thousand = delete_required_space + hundred_padded | pynutil.insert(ZERO * 3)
        # ಎರಡು ಸಾವಿರದ ಐನೂರು or ಎರಡು ಸಾವಿರದೈನೂರು
        after_thousand |= joined(hundred_padded)
        thousands = scale_slot("thousand") + after_thousand
        after_lakh = delete_required_space + thousands | pynutil.insert(ZERO * 2) + after_thousand

        # ಹತ್ತೊಂಬತ್ತು ನೂರು ಹನ್ನೆರಡು -> ೧೯೧೨, but ಐವತ್ತು ನೂರು ರೂಪಾಯಿ is "fifty or a hundred rupees"
        teen_hundreds = (
            self.graph_teens_and_ties @ pynini.difference(NEMO_KN_DIGIT**2, NEMO_KN_DIGIT + ZERO)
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

        # ನೂರು ಲಕ್ಷ ಕೋಟಿ. More than 99 lakhs are only counted in lakhs of crores
        hundred_lakhs = pynutil.add_weight(hundred + delete_space + delete_scale("lakh") + after_lakh, 0.01)

        # ಎರಡೂವರೆ -> ೨೫೦, i.e. the number in hundredths. The final ಉ of the number is lengthened, or it stands apart.
        quarters = _load_inverted_tsv("data/numbers/quarters.tsv")
        lengthened = pynini.closure(NEMO_SIGMA) + pynini.cross("ೂ", "ು")
        self.graph_with_lengthened_ending = (lengthened @ self.graph_two_digit).optimize()
        in_hundredths = (
            self.graph_with_lengthened_ending + delete_space + quarters
            | self.graph_two_digit + delete_required_space + quarters
        ).optimize()
        # ಅರ್ಧ ಕೋಟಿ -> ೫೦೦೦೦೦೦
        part = _load_inverted_tsv("data/numbers/parts.tsv") + delete_required_space
        amount = in_hundredths + delete_space | part
        scaled_quarters = pynutil.add_weight(
            pynini.union(
                in_hundredths + delete_space + delete_scale("hundred"),
                amount + delete_scale("thousand") + pynutil.insert(ZERO),
                amount + delete_scale("lakh") + after_thousand,
            ),
            0.01,
        ).optimize()
        quarter_crores = (
            amount + delete_scale("crore") + (delete_required_space + thousands | pynutil.insert(ZERO * 5))
        )

        crore_multiplier = (below_crore | hundred_lakhs | scaled_quarters) + delete_space | pynutil.insert(
            "೧", weight=BARE_SCALE_WEIGHT
        )
        crores = (
            crore_multiplier + delete_scale("crore") + (delete_required_space + below_crore | pynutil.insert(ZERO * 7))
        )

        strip_leading_zeros = pynutil.delete(pynini.closure(ZERO)) + (
            pynini.difference(NEMO_KN_DIGIT, ZERO) + pynini.closure(NEMO_KN_DIGIT)
        )
        integers = below_crore | hundred_lakhs | crores | scaled_quarters | pynutil.add_weight(quarter_crores, 0.01)
        # integers of one or more, without zero. May end in a genitive: ಐದು ಸಾವಿರದ
        self.graph_with_genitive = (integers @ strip_leading_zeros).optimize()

        # The genitive of a scale links it to the rest of the number. At the end of a number it is an ending to keep.
        self.linking_scales = pynini.union("ಸಾವಿರದ", "ಸಾವಿರದಾ", "ಲಕ್ಷದ", "ಕೋಟಿಯ", "ನೂರಾ")
        ends_in_link = NEMO_SIGMA + self.linking_scales
        self.graph_positive = (pynini.difference(NEMO_SIGMA, ends_in_link) @ self.graph_with_genitive).optimize()

        # numbers that are already written with digits stay as they are
        written_digits = pynutil.add_weight(pynini.closure(NEMO_KN_DIGIT, 1), 20.0)

        self.graph_no_exception = (self.graph_positive | self.graph_zero | written_digits).optimize()

        # ಒಂದು, ಎರಡು, ಮೂರು and a bare ಲಕ್ಷ or ಕೋಟಿ are more often words than numbers: "ಕೋಟಿ ನಮನ"
        self.exceptions = pynini.string_file(get_abs_path("data/numbers/labels_exception.tsv")).project("input")
        # As a word, a scale is as dear as one without a multiplier, so that "ಎರಡೂವರೆ ಲಕ್ಷ" is not split either
        scales = pynini.union(*[word for _, word in scale_markers])
        self.weighted_exceptions = pynini.difference(self.exceptions, scales) | pynutil.add_weight(
            pynini.intersect(self.exceptions, scales), BARE_SCALE_WEIGHT
        )
        self.graph = (
            pynini.difference(pynini.project(self.graph_no_exception, "input").rmepsilon(), self.exceptions).optimize()
            @ self.graph_no_exception
        ).optimize()

        # Case endings replace the final ಉ: ಹತ್ತು + ಅಲ್ಲಿ -> ಹತ್ತರಲ್ಲಿ, written ೧೦ರಲ್ಲಿ
        self.graph_stem = ((NEMO_SIGMA + pynutil.insert("ು")) @ self.graph_positive).optimize()
        case_endings = load_labels(get_abs_path("data/numbers/case_endings.tsv"))
        # After a scale without a genitive, 1 to 10 can be a word of its own: ಐನೂರು ಎರಡನ್ನೂ, "500, both", not ನೂರ ಎರಡನ್ನೂ.
        # The endings of a year always join them: ಎರಡು ಸಾವಿರ ಎಂಟರಲ್ಲಿ, "in 2008"
        one_to_ten = pynini.project(self.graph_stem @ (NEMO_KN_DIGIT | pynini.accep("೧೦")), "input").rmepsilon()
        self.plain_scale = pynini.union("ನೂರು", "ಸಾವಿರ", "ಲಕ್ಷ", "ಕೋಟಿ")
        self.linked_stem = pynini.difference(
            NEMO_SIGMA, NEMO_SIGMA + self.plain_scale + NEMO_SPACE + one_to_ten
        ).optimize()

        self.case_endings = pynini.union(*[_accept_ending(row[0]) for row in case_endings]).optimize()
        words = pynini.union("೧", "೨", "೩")
        inflected_stem = (self.graph_stem @ pynini.difference(pynini.closure(NEMO_KN_DIGIT, 1), words)).optimize()
        # ರಲ್ಲಿದೆ and ರಿಂದಲೇ join as well. ೂ, "also" or "both", only joins in the endings that are listed
        year_endings = [row[0] for row in load_labels(get_abs_path("data/numbers/year_endings.tsv"))]
        longer = pynini.union(*[_accept_ending(e) for e in year_endings if e not in ("ನ್ನು", "ಕ್ಕೆ", "ಕ್ಕೂ")])
        longer = pynini.difference(longer.optimize().rmepsilon(), NEMO_SIGMA + "ೂ")
        year_endings = pynini.union(longer, *year_endings)
        other_endings = pynini.difference(self.case_endings, year_endings.optimize().rmepsilon())
        inflected = (
            insert_field("integer", inflected_stem)
            + insert_space
            + insert_field("morphosyntactic_features", year_endings)
        )
        inflected |= (
            insert_field("integer", self.linked_stem @ inflected_stem)
            + insert_space
            + insert_field("morphosyntactic_features", other_endings)
        )

        # ಎರಡು ಲಕ್ಷ ಐವತ್ತು ಸಾವಿರಕ್ಕೆ -> ೨೫೦೦೦೦ಕ್ಕೆ, but a bare ಸಾವಿರಕ್ಕೆ is a word
        scales_with_ending = []
        scale_endings = {}
        for scale, ending in load_labels(get_abs_path("data/numbers/scale_endings.tsv")):
            scale_endings.setdefault(scale, []).append(_accept_ending(ending))
        for scale, endings in scale_endings.items():
            ending = pynini.union(*endings).optimize()
            scales_with_ending.append(pynini.accep(scale) + ending)
            multiplied = pynini.difference(NEMO_SIGMA + scale, scale) @ self.graph_positive
            inflected |= (
                insert_field("integer", multiplied) + insert_space + insert_field("morphosyntactic_features", ending)
            )

        self.scales_with_ending = pynini.union(*scales_with_ending).optimize()  # for ContextFst

        self.negative = pynutil.insert('negative: "-" ') + pynutil.delete(MINUS) + delete_required_space
        self.optional_minus = pynini.closure(self.negative, 0, 1)
        plain = insert_field("integer", self.graph)
        negative_plain = self.negative + insert_field("integer", self.graph_no_exception)
        self.fst = self.add_tokens(plain | negative_plain | self.optional_minus + inflected).optimize()
