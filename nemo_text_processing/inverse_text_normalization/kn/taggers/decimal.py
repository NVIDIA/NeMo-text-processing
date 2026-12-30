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
    GraphFst,
    convert_space,
    delete_required_space,
    insert_field,
    insert_space,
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

        point = pynutil.delete(pynini.string_file(get_abs_path("data/decimal/point.tsv")).project("input"))
        quantities = pynini.string_file(get_abs_path("data/numbers/quantities.tsv")).project("input")

        digit = cardinal.graph_digit | cardinal.graph_zero
        digits = digit + pynini.closure(delete_required_space + digit)
        # ಮೂರು ಪಾಯಿಂಟ್ ಇಪ್ಪತ್ತೈದು -> ೩.೨೫
        fractional = digits | cardinal.graph_teens_and_ties

        integer = insert_field("integer_part", cardinal.graph_no_exception) + insert_space + delete_required_space
        self.graph_without_quantity = (
            pynini.closure(integer, 0, 1)
            + point
            + delete_required_space
            + insert_field("fractional_part", fractional)
        ).optimize()
        self.graph_quantity = (
            delete_required_space + insert_space + insert_field("quantity", convert_space(quantities))
        ).optimize()
        self.graph = (self.graph_without_quantity + pynini.closure(self.graph_quantity, 0, 1)).optimize()

        self.fst = self.add_tokens(cardinal.optional_minus + self.graph).optimize()
