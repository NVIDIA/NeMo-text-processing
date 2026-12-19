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

from nemo_text_processing.text_normalization.base.graph_utils import TokenFst, get_abs_path, insert_space
from nemo_text_processing.text_normalization.base import Decimal


def get_quantity(decimal):
    suffix = pynini.union("万", "億", "兆")
    numbers = decimal
    res = numbers + pynutil.insert(' quantity: "') + suffix + pynutil.insert('"')

    return res


class DecimalFst(Decimal):
    """
    Finite state transducer for classifying decimal
        e.g. 一点五 -> decimnl { integer_part: "1" fractional_part: "5" }
        e.g. 一点五万 -> decimal { integer_part: "1" fractional_part: "5" quantity: "万" }
    """

    layout = [
        ["integer_part", "fractional_part"],
        ["integer_part", "fractional_part", "quantity"],
        ["negative", "integer_part", "fractional_part"],
        ["negative", "integer_part", "fractional_part", "quantity"],
    ]

    def __init__(self, cardinal: TokenFst, weight: float = 0):
        super().__init__(name="decimal", weight=weight)

        cardinals = cardinal.just_cardinals
        graph_zero = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.ja.inverse_normalizer", "data/numbers/zero.tsv")
        )
        graph_digit = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.ja.inverse_normalizer", "data/numbers/digit.tsv"
            )
        )
        after_decimal = pynini.closure(graph_zero | graph_digit)

        decimal_point = pynutil.delete("点")
        fractional_component = pynutil.insert("fractional_part: \"") + after_decimal + pynutil.insert("\"")
        integer_component = pynutil.insert("integer_part: \"") + cardinals + pynutil.insert("\"")

        graph_decimal_regular = integer_component + decimal_point + insert_space + fractional_component
        graph_deicimal_larger = get_quantity(graph_decimal_regular)

        self.decimal = graph_decimal_regular | graph_deicimal_larger
        self.just_decimal = cardinals + pynini.cross("点", ".") + after_decimal

        graph_sign = (
            pynutil.insert("negative: \"") + (pynini.cross("マイナス", "-") | pynini.accep("-")) + pynutil.insert("\"")
        )

        final_graph = (
            (graph_sign + insert_space + graph_decimal_regular)
            | (graph_sign + insert_space + graph_deicimal_larger)
            | graph_decimal_regular
            | graph_deicimal_larger
        )

        final_graph = self.add_tokens(final_graph)
        self.fst = final_graph.optimize()
