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
    Finite state transducer for verbalizing Korean measure tokens into surface text.
        measure { cardinal { integer: "<...>" } units: "<...>" }

    Converts tokens like:
        measure { cardinal { integer: "이" } units: "킬로그램" }
        measure { fraction { numerator: "이" denominator: "삼" } units: "킬로미터" }

    into surface text:
        "이 킬로그램", "삼분의 이 킬로미터"

    Args:
        deterministic: If True, outputs a single normalized form.
        decimal: DecimalFst
        cardinal: CardinalFst
        fraction: FractionFst
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["cardinal", "units"],
        ["decimal", "units"],
        ["fraction", "units"],
        ["units", "cardinal"],
        ["units", "cardinal", "preserve_order"],
        ["units", "decimal"],
        ["units", "decimal", "preserve_order"],
        ["units", "fraction"],
        ["units", "fraction", "preserve_order"],
    ]

    def __init__(
        self,
        decimal: TokenFst = None,
        cardinal: TokenFst = None,
        fraction: TokenFst = None,
        deterministic: bool = True,
        weight: float = 0,
    ):
        super().__init__(name="measure", deterministic=deterministic, weight=weight)

        # Combine all numeric verbalizers
        graph_cardinal = cardinal.fst
        graph_decimal = decimal.fst
        graph_fraction = fraction.fst

        # Add a space after "마이너스" if it appears within numeric blocks
        minus_space_rewrite = pynini.cdrewrite(pynini.cross("마이너스", "마이너스 "), "", "", NEMO_SIGMA).optimize()

        # Apply rewrite to each numeric subgraph to ensure spacing after "마이너스"
        cardinal_spaced = graph_cardinal @ minus_space_rewrite
        fraction_spaced = graph_fraction @ minus_space_rewrite
        decimal_spaced = graph_decimal @ minus_space_rewrite

        # Combine all supported numeric types (cardinal | decimal | fraction)
        number_block = decimal_spaced | cardinal_spaced | fraction_spaced

        # Extract and output unit string
        units = (
            pynini.closure(delete_space)
            + pynutil.delete("units:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )

        # Normal form: <number> <unit>
        main = number_block + insert_space + units

        # preserve_order form: <unit> <number>
        preserve_order = (
            pynini.closure(delete_space)
            + pynutil.delete("preserve_order:")
            + pynini.closure(delete_space)
            + pynutil.delete("true")
        )
        alt = units + insert_space + number_block + pynini.closure(preserve_order)

        graph = main | alt

        # Merge and clean tokens
        self.fst = self.delete_tokens(graph).optimize()
