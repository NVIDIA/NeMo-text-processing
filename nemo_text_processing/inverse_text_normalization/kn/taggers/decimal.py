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
    delete_space,
    insert_field,
    insert_space,
    integer_to_kannada,
)
from nemo_text_processing.inverse_text_normalization.kn.utils import get_abs_path


class DecimalFst(GraphFst):
    """
    Finite state transducer for classifying Kannada decimals, e.g.
        ಮೈನಸ್ ಎರಡು ಬಿಂದು ಐದು -> decimal { negative: "-" integer_part: "೨" fractional_part: "೫" }
        ಒಂದು ಬಿಂದು ಐದು ಕೋಟಿ -> decimal { integer_part: "೧" fractional_part: "೫" quantity: "ಕೋಟಿ" }

    Args:
        cardinal: CardinalFst
    """

    def __init__(self, cardinal: GraphFst):
        super().__init__(name="decimal", kind="classify")

        points = pynini.string_file(get_abs_path("data/decimal/point.tsv")).project("input")
        point = pynutil.delete(points) + delete_required_space
        quantities = pynini.string_file(get_abs_path("data/numbers/quantities.tsv")).project("input")

        digit = cardinal.graph_digit | cardinal.graph_zero
        digits = digit + pynini.closure(delete_required_space + digit)
        # ಮೂರು ಪಾಯಿಂಟ್ ಇಪ್ಪತ್ತೈದು -> ೩.೨೫
        fractional = digits | cardinal.graph_teens_and_ties

        integer = insert_field("integer_part", cardinal.graph_no_exception) + insert_space + delete_required_space
        fraction = insert_field("fractional_part", fractional)
        self.graph_without_quantity = (integer + point + fraction).optimize()
        self.graph_quantity = (
            delete_required_space + insert_space + insert_field("quantity", convert_space(quantities))
        ).optimize()
        self.graph = (self.graph_without_quantity + pynini.closure(self.graph_quantity, 0, 1)).optimize()

        # Before a unit or a currency, ದಶಾಂಶ ಐದು is .೫. But ಬಿಂದು and ಪಾಯಿಂಟ್ are also a dot, a place or a score, as in
        # "ಪಿಕಪ್ ಪಾಯಿಂಟ್ ಎರಡು ಕಿಲೋಮೀಟರ್ ದೂರ". So ಪಾಯಿಂಟ್ needs more digits, and not two in a row, because ಎರಡು ಮೂರು can be
        # "two or three". MeasureFst accepts one digit as well for units that do not measure a distance.
        in_a_row = pynini.union(*[integer_to_kannada(11 * first + 1) for first in range(1, 9)])
        more_digits = digits @ pynini.difference(NEMO_KN_DIGIT ** (2, ...), in_a_row)
        spoken_points = pynini.union("ಪಾಯಿಂಟ್", "ಪಾಯಿಂಟ")
        decimal_words = pynini.difference(points, "ಬಿಂದು" | spoken_points)
        after_decimal_word = pynutil.delete(decimal_words) + delete_required_space
        after_point = pynutil.delete(spoken_points) + delete_required_space
        self.graph_after_point = (after_point + fraction).optimize()
        more_after_point = after_point + insert_field("fractional_part", more_digits)
        optional_quantity = pynini.closure(self.graph_quantity, 0, 1)
        self.graph_without_integer = (
            (after_decimal_word + fraction | more_after_point) + optional_quantity
        ).optimize()
        # In "ದಶಾಂಶ ಎರಡು ಸ್ಥಾನಗಳು", two decimal places, it is a noun
        two_digits = insert_field("fractional_part", digit + pynini.closure(delete_required_space + digit, 1))
        without_integer = after_decimal_word + (two_digits + optional_quantity | fraction + self.graph_quantity)
        without_integer |= more_after_point + optional_quantity

        # ಏಳು ಬಿಂದು ಐದರಷ್ಟು -> ೭.೫ರಷ್ಟು
        last_digits = pynini.closure(digit + delete_required_space) + cardinal.graph_stem @ NEMO_KN_DIGIT
        inflected = (
            integer
            + point
            + insert_field("fractional_part", last_digits | cardinal.graph_stem @ NEMO_KN_DIGIT**2)
            + insert_space
            + insert_field("morphosyntactic_features", cardinal.case_endings)
        )

        # ಎರಡೂವರೆ, ಎರಡು ಕಾಲು, ಅರ್ಧ. Only decimals next to a unit or currency: "ಅರ್ಧ ಕಿಲೋ" -> ೦.೫ kg
        as_fields = (
            insert_field("integer_part", NEMO_KN_DIGIT)
            + pynini.cross(".", " ")
            + insert_field("fractional_part", pynini.closure(NEMO_KN_DIGIT, 1))
        )
        parts = pynini.string_file(get_abs_path("data/decimal/parts.tsv")).invert() @ as_fields
        quarters = pynini.string_file(get_abs_path("data/decimal/quarters.tsv")).invert()
        whole = (
            insert_field("integer_part", cardinal.graph_with_lengthened_ending) + delete_space
            | insert_field("integer_part", cardinal.graph_two_digit) + delete_required_space
        )
        self.graph_quarters = (whole + insert_space + insert_field("fractional_part", quarters) | parts).optimize()

        graph = cardinal.optional_minus + (self.graph | inflected) | cardinal.negative + point + fraction
        self.fst = self.add_tokens(graph | without_integer).optimize()
