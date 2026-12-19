# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

from nemo_text_processing.text_normalization.base import Measure
from nemo_text_processing.text_normalization.base.graph_utils import TokenFst, delete_field, delete_space, insert_space
from nemo_text_processing.text_normalization.lang.vi.graph_utils import extract_field, extract_wrapper_content


class MeasureFst(Measure):
    """
    Finite state transducer for verbalizing measure for Vietnamese, e.g.
        measure { negative: "true" cardinal { integer: "mười hai" } units: "ki lô gam" } -> âm mười hai ki lô gam
        measure { decimal { integer_part: "mười hai" fractional_part: "năm" } units: "ki lô gam" } -> mười hai phẩy năm ki lô gam
        measure { cardinal { integer: "một" } units: "ki lô gam" } -> một ki lô gam

    Args:
        decimal: DecimalFst verbalizer
        cardinal: CardinalFst verbalizer
        fraction: FractionFst verbalizer
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["cardinal", "units"],
        ["decimal", "units"],
        ["fraction", "units"],
        ["negative", "cardinal", "units"],
        ["negative", "decimal", "units"],
        ["negative", "fraction", "units"],
        ["negative", "units", "cardinal"],
        ["negative", "units", "cardinal", "preserve_order"],
        ["negative", "units", "decimal"],
        ["negative", "units", "decimal", "preserve_order"],
        ["negative", "units", "fraction"],
        ["negative", "units", "fraction", "preserve_order"],
        ["units", "cardinal"],
        ["units", "cardinal", "preserve_order"],
        ["units", "decimal"],
        ["units", "decimal", "preserve_order"],
        ["units", "fraction"],
        ["units", "fraction", "preserve_order"],
    ]

    def __init__(
        self, decimal: TokenFst, cardinal: TokenFst, fraction: TokenFst, deterministic: bool = True, weight: float = 0
    ):
        super().__init__(name="measure", deterministic=deterministic, weight=weight)

        # Extract components
        unit = extract_field("units")

        # Handle negative sign - Vietnamese uses "âm" for negative numbers
        optional_negative = pynini.closure(
            pynini.cross("negative: \"true\"", "âm ") + pynini.closure(delete_space), 0, 1
        )
        if not deterministic:
            # Alternative ways to say negative in Vietnamese
            optional_negative |= pynini.closure(
                pynini.cross("negative: \"true\"", "trừ ") + pynini.closure(delete_space), 0, 1
            )

        # Combine all number types into single graph
        number_graph = (
            extract_wrapper_content("decimal", decimal.numbers)
            | extract_wrapper_content("cardinal", cardinal.numbers)
            | extract_wrapper_content("fraction", fraction.numbers)
        )

        # Main pattern: [negative] number + space + unit (most common case)
        graph = optional_negative + number_graph + pynini.closure(delete_space) + insert_space + unit

        # Handle preserve_order: [negative] unit + space + number
        graph |= delete_field(
            optional_negative + unit + pynini.closure(delete_space) + insert_space + number_graph, "preserve_order"
        )

        self.fst = self.delete_tokens(graph).optimize()
