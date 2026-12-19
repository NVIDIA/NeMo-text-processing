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

from nemo_text_processing.text_normalization.base import Decimal
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_DIGIT_ARABIC,
    TokenFst,
    get_abs_path,
    insert_space,
)


class DecimalFst(Decimal):
    """
    Finite state transducer for classifying decimal, e.g.
        0.5 -> decimal { integer_part: "零" fractional_part: "五" }
        0.05 -> decimal { integer_part: "零" fractional_part: "零五" }
        -0.5万 -> decimal { negative: "マイナス" integer_part: "零" fractional_part: "五" quantity: "万"}

    Args:
        cardinal: CardinalFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [["integer_part", "fractional_part"], ["negative", "integer_part", "fractional_part"]]

    def __init__(self, cardinal: TokenFst, deterministic: bool = True, weight: float = 0):
        super().__init__(name="decimal", deterministic=deterministic, weight=weight)

        cardinal_before_decimal = cardinal.just_cardinals
        cardinal_after_decimal = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.ja.normalizer", "data/numbers/digit.tsv")
        )
        zero_decimal = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.ja.normalizer", "data/numbers/zero_decimal.tsv")
        )
        decimal_point = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.ja.normalizer", "data/numbers/decimal_point.tsv"
            )
        )
        decimal_separator = pynini.project(decimal_point, "input")
        sign = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.ja.normalizer", "data/numbers/sign.tsv")
        )

        graph_integer = (
            pynutil.insert('integer_part: "')
            + (
                zero_decimal
                | (pynini.difference(NEMO_DIGIT_ARABIC, "0") @ cardinal_before_decimal)
                | (pynini.closure(NEMO_DIGIT_ARABIC, 2) @ cardinal_before_decimal)
            )
            + pynutil.insert('"')
        )
        graph_fraction = (
            pynutil.insert('fractional_part: "')
            + pynini.closure((cardinal_after_decimal | zero_decimal), 1)
            + pynutil.insert('"')
        )
        graph_decimal_no_sign = graph_integer + pynutil.delete(decimal_separator) + insert_space + graph_fraction

        graph_optional_sign = pynutil.insert('negative: "') + sign + pynutil.insert('"')

        graph_decimal = graph_decimal_no_sign | (graph_optional_sign + insert_space + graph_decimal_no_sign)

        self.just_decimal = graph_decimal_no_sign.optimize()

        final_graph = self.add_tokens(graph_decimal)
        self.fst = final_graph.optimize()
