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
    NEMO_SIGMA,
    TokenFst,
    delete_double_quote,
    delete_space,
    insert_space,
)
from nemo_text_processing.text_normalization.base import Measure


class MeasureFst(Measure):
    """
    Finite state transducer for verbalizing measure, e.g.
        measure { negative: "true" cardinal { integer: "twelve" } units: "kilograms" } -> minus twelve kilograms
        measure { decimal { integer_part: "twelve" fractional_part: "five" } units: "kilograms" } -> twelve point five kilograms
        tokens { measure { units: "covid" decimal { integer_part: "nineteen"  fractional_part: "five" }  } } -> covid nineteen point five

    Args:
        decimal: DecimalFst
        cardinal: CardinalFst
        fraction: FractionFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["cardinal", "units"],
        ["cardinal", "units", "preserve_order"],
        ["decimal", "units"],
        ["fraction", "units"],
        ["units", "cardinal"],
        ["units", "cardinal", "preserve_order"],
        ["units", "decimal"],
        ["units", "decimal", "preserve_order"],
    ]

    def __init__(
        self, decimal: TokenFst, cardinal: TokenFst, fraction: TokenFst, deterministic: bool = True, weight: float = 0
    ):
        super().__init__(name="measure", deterministic=deterministic, weight=weight)
        optional_sign = cardinal.optional_sign
        unit = (
            pynutil.delete("units: \"")
            + pynini.difference(pynini.closure(NEMO_NOT_QUOTE, 1), pynini.union("address", "math"))
            + delete_double_quote
            + pynini.closure(delete_space)
        )

        if not deterministic:
            unit |= pynini.compose(unit, pynini.cross(pynini.union("inch", "inches"), "\""))

        graph_decimal = (
            pynutil.delete("decimal {")
            + pynini.closure(delete_space)
            + optional_sign
            + pynini.closure(delete_space)
            + decimal.numbers
            + pynini.closure(delete_space)
            + pynutil.delete("}")
        )

        if not deterministic:
            graph_decimal |= pynini.compose(
                graph_decimal,
                NEMO_SIGMA
                + (
                    pynini.cross(" point five", " and a half")
                    | pynini.cross("zero point five", "half")
                    | pynini.cross(" point two five", " and a quarter")
                    | pynini.cross("zero point two five", "quarter")
                ),
            ).optimize()

        graph_cardinal = (
            pynutil.delete("cardinal {")
            + pynini.closure(delete_space)
            + optional_sign
            + pynini.closure(delete_space)
            + cardinal.numbers
            + pynini.closure(delete_space)
            + pynutil.delete("}")
        )

        graph_fraction = (
            pynutil.delete("fraction {")
            + pynini.closure(delete_space)
            + fraction.graph
            + pynini.closure(delete_space)
            + pynutil.delete("}")
        )

        graph = (graph_cardinal | graph_decimal | graph_fraction) + pynini.closure(delete_space) + insert_space + unit

        # SH adds "preserve_order: true" by default
        preserve_order = (
            pynutil.delete("preserve_order:")
            + pynini.closure(delete_space)
            + pynutil.delete("true")
            + pynini.closure(delete_space)
        )
        graph |= (
            unit
            + insert_space
            + (graph_cardinal | graph_decimal)
            + pynini.closure(delete_space)
            + pynini.closure(preserve_order)
        )
        # for only unit
        graph |= (
            pynutil.delete("cardinal { integer: \"-\"")
            + pynini.closure(delete_space)
            + pynutil.delete("}")
            + pynini.closure(delete_space)
            + unit
            + pynini.closure(preserve_order)
        )
        address = (
            pynutil.delete("units: \"address\" ")
            + pynini.closure(delete_space)
            + graph_cardinal
            + pynini.closure(delete_space)
            + pynini.closure(preserve_order)
        )
        math = (
            pynutil.delete("units: \"math\" ")
            + pynini.closure(delete_space)
            + graph_cardinal
            + pynini.closure(delete_space)
            + pynini.closure(preserve_order)
        )
        graph |= address | math

        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
