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

from nemo_text_processing.text_normalization.base import Money
from nemo_text_processing.text_normalization.base.graph_utils import NEMO_SPACE, TokenFst, get_abs_path


class MoneyFst(Money):
    """
    Finite state transducer for classifying money
        e.g. 오만 삼천원 -> money { integer_part: "53000" currency: "₩" }

    Args:
        cardinal: CardinalFst
        decimal: DecimalFst
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [["integer_part", "currency"]]

    def __init__(self, cardinal: TokenFst, decimal: TokenFst, weight: float = 0):
        super().__init__(name="money", weight=weight)

        decimals = decimal.just_decimal
        currency = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.ko.inverse_normalizer", "data/currency.tsv")
        )

        man_as_10000 = pynini.cross("만", "10000")
        number_for_money = decimals | man_as_10000

        # Accepting space if there are one between integer and currency
        spacing = pynini.closure(pynini.accep(NEMO_SPACE), 0, 1)
        graph_integer = pynutil.insert('integer_part: "') + number_for_money + pynutil.insert('"') + spacing
        graph_unit = pynutil.insert(" currency: \"") + currency + pynutil.insert("\"")

        graph_final = graph_integer + graph_unit

        final_graph = self.add_tokens(graph_final)
        self.fst = final_graph.optimize()
