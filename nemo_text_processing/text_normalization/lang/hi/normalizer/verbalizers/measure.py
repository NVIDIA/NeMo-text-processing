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

from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_NOT_QUOTE,
    TokenFst,
    delete_double_quote,
    delete_space,
    insert_space,
)
from nemo_text_processing.text_normalization.base import Measure


class MeasureFst(Measure):
    """
    Finite state transducer for verbalizing measure, e.g.
        measure { negative: "true" cardinal { integer: "बारह" } units: "किलोग्राम" } -> ऋणात्मक बारह किलोग्राम
        measure { decimal { integer_part: "बारह" fractional_part: "दो" } units: "किलोग्राम" } -> बारह दशमलव दो किलोग्राम


    Args:
        decimal: DecimalFst
        cardinal: CardinalFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["cardinal", "units"],
        ["decimal", "units"],
        ["units", "cardinal"],
        ["units", "cardinal", "preserve_order"],
    ]

    def __init__(self, cardinal: TokenFst, decimal: TokenFst, deterministic: bool = True, weight: float = 0):
        super().__init__(name="measure", deterministic=deterministic, weight=weight)

        optional_graph_negative = pynini.closure(
            pynutil.insert("negative: ") + pynini.cross("-", "\"true\"") + insert_space,
            0,
            1,
        )

        unit = (
            pynutil.delete("units: \"")
            + pynini.difference(pynini.closure(NEMO_NOT_QUOTE, 1), pynini.accep("address"))
            + delete_double_quote
            + pynini.closure(delete_space)
        )

        graph_decimal = (
            pynutil.delete("decimal {")
            + pynini.closure(delete_space)
            + optional_graph_negative
            + pynini.closure(delete_space)
            + decimal.numbers
            + pynini.closure(delete_space)
            + pynutil.delete("}")
        )

        graph_cardinal = (
            pynutil.delete("cardinal {")
            + pynini.closure(delete_space)
            + optional_graph_negative
            + pynini.closure(delete_space)
            + cardinal.numbers
            + pynini.closure(delete_space)
            + pynutil.delete("}")
        )

        graph = (graph_cardinal | graph_decimal) + pynini.closure(delete_space) + insert_space + unit

        preserve_order = (
            pynutil.delete("preserve_order:")
            + pynini.closure(delete_space)
            + pynutil.delete("true")
            + pynini.closure(delete_space)
        )
        address = (
            pynutil.delete("units: \"address\" ")
            + pynini.closure(delete_space)
            + graph_cardinal
            + pynini.closure(delete_space)
            + pynini.closure(preserve_order)
        )

        graph |= address

        self.decimal = graph_decimal
        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
