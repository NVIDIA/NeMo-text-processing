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
from pynini.lib import pynutil

from nemo_text_processing.text_normalization.base import Decimal
from nemo_text_processing.text_normalization.base.graph_utils import TokenFst, get_abs_path, insert_space

quantities = pynini.string_file(
    get_abs_path("nemo_text_processing.text_normalization.lang.de.normalizer", "data/numbers/quantities.tsv")
)


def get_quantity(decimal: 'pynini.FstLike', cardinal_up_to_hundred: 'pynini.FstLike') -> 'pynini.FstLike':
    """
    Returns FST that transforms either a cardinal or decimal followed by a quantity into a numeral,
    e.g. 1 million -> integer_part: "eine" quantity: "million"
    e.g. 1.4 million -> integer_part: "eins" fractional_part: "vier" quantity: "million"

    Args:
        decimal: decimal FST
        cardinal_up_to_hundred: cardinal FST
    """
    numbers = cardinal_up_to_hundred

    res = (
        pynutil.insert("integer_part: \"")
        + numbers
        + pynutil.insert("\"")
        + pynini.accep(" ")
        + pynutil.insert("quantity: \"")
        + quantities
        + pynutil.insert("\"")
    )
    res |= decimal + pynini.accep(" ") + pynutil.insert("quantity: \"") + quantities + pynutil.insert("\"")
    return res


class DecimalFst(Decimal):
    """
    Finite state transducer for classifying decimal, e.g.
        -11,4006 billion -> decimal { negative: "true" integer_part: "elf"  fractional_part: "vier null null sechs" quantity: "billion" preserve_order: true }
        1 billion -> decimal { integer_part: "eins" quantity: "billion" preserve_order: true }
    Args:
        cardinal: CardinalFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["integer_part", "fractional_part", "preserve_order"],
        ["integer_part", "fractional_part", "quantity", "preserve_order"],
        ["integer_part", "quantity", "preserve_order"],
        ["negative", "integer_part", "fractional_part", "preserve_order"],
        ["negative", "integer_part", "fractional_part", "quantity", "preserve_order"],
        ["negative", "integer_part", "quantity", "preserve_order"],
    ]

    def __init__(self, cardinal: TokenFst, deterministic: bool = True, weight: float = 0):
        super().__init__(name="decimal", deterministic=deterministic, weight=weight)

        graph_digit = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.de.normalizer", "data/numbers/digit.tsv")
        ).invert()
        graph_digit |= pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.de.normalizer", "data/numbers/zero.tsv")
        ).invert()
        graph_digit |= pynini.cross("1", "eins")
        self.graph = graph_digit + pynini.closure(insert_space + graph_digit).optimize()

        point = pynutil.delete(",")
        optional_graph_negative = pynini.closure(pynutil.insert("negative: ") + pynini.cross("-", "\"true\" "), 0, 1)

        self.graph_fractional = pynutil.insert("fractional_part: \"") + self.graph + pynutil.insert("\"")
        self.graph_integer = pynutil.insert("integer_part: \"") + cardinal.graph + pynutil.insert("\"")
        final_graph_wo_sign = self.graph_integer + point + insert_space + self.graph_fractional

        self.final_graph_wo_negative = final_graph_wo_sign | get_quantity(
            final_graph_wo_sign, cardinal.graph_hundred_component_at_least_one_none_zero_digit
        )
        final_graph = optional_graph_negative + self.final_graph_wo_negative
        final_graph += pynutil.insert(" preserve_order: true")

        final_graph = self.add_tokens(final_graph)

        self.fst = final_graph.optimize()
