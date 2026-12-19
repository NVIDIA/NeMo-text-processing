# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# Copyright 2015 and onwards Google, Inc.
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

from nemo_text_processing.text_normalization.base import Money
from nemo_text_processing.text_normalization.base.graph_utils import (
    INPUT_LOWER_CASED,
    NEMO_SIGMA,
    TokenFst,
    convert_space,
    delete_extra_space,
    get_abs_path,
)


class MoneyFst(Money):
    """
    Finite state transducer for classifying money
        e.g. քսան հազար դրամ -> tokens { money { integer_part: "20000" currency: "֏" } }

    Args:
        cardinal: CardinalFst
        decimal: DecimalFst
        input_case: accepting either "lower_cased" or "cased" input.
        (input_case is not necessary everything is made for lower_cased input)
        TODO add cased input support
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["fractional_part", "currency"],
        ["fractional_part", "quantity", "currency"],
        ["integer_part", "currency"],
        ["integer_part", "fractional_part", "currency"],
        ["integer_part", "fractional_part", "quantity", "currency"],
        ["integer_part", "quantity", "currency"],
    ]

    def __init__(self, cardinal: TokenFst, decimal: TokenFst, input_case: str = INPUT_LOWER_CASED, weight: float = 0):
        super().__init__(name="money", weight=weight)
        # quantity, integer_part, fractional_part, currency

        cardinal_graph = cardinal.graph_no_exception
        graph_decimal_final = decimal.final_graph_wo_negative
        unit = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.hy.inverse_normalizer", "data/currency.tsv")
        )
        unit_singular = pynini.invert(unit)

        graph_unit_singular = pynutil.insert("currency: \"") + (unit_singular @ convert_space) + pynutil.insert("\"")

        graph_integer = (
            pynutil.insert("integer_part: \"")
            + (NEMO_SIGMA @ cardinal_graph)
            + pynutil.insert("\"")
            + delete_extra_space
            + graph_unit_singular
        )
        graph_decimal = graph_decimal_final + delete_extra_space + graph_unit_singular
        final_graph = graph_integer | graph_decimal

        final_graph = self.add_tokens(final_graph)
        self.fst = final_graph.optimize()
