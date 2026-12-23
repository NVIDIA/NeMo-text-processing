# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# Copyright (c) 2026, Doruk Dumlu.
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

from nemo_text_processing.text_normalization.en.graph_utils import NEMO_DIGIT, NEMO_SPACE, GraphFst
from nemo_text_processing.text_normalization.tr.graph_utils import attach_suffix


def get_fractional_graph(cardinal: GraphFst) -> "pynini.FstLike":
    """
    The digits after the decimal separator, read as written: leading zeros one by one, the rest as a number, e.g.
        "5" -> "beş", "05" -> "sıfır beş", "50" -> "elli", "0" / "00" -> "sıfır"

    Args:
        cardinal: CardinalFst

    Returns:
        an fst over digit strings
    """
    zeros = pynini.closure(pynini.cross("0", "sıfır" + NEMO_SPACE))
    rest = ((NEMO_DIGIT - "0") + pynini.closure(NEMO_DIGIT)) @ cardinal.graph
    all_zeros = pynini.cross(pynini.closure("0", 1), "sıfır")
    return (zeros + rest | all_zeros).optimize()


class DecimalFst(GraphFst):
    """
    Finite state transducer for classifying decimals, e.g.
        "3,5" -> decimal { integer_part: "üç" fractional_part: "beş" }
        "-0,05" -> decimal { negative: "true" integer_part: "sıfır" fractional_part: "sıfır beş" }
        "1.250,75" -> decimal { integer_part: "bin iki yüz elli" fractional_part: "yetmiş beş" }
        "3,5'e" -> decimal { integer_part: "üç" fractional_part: "beşe" }
        "3.5" -> decimal { integer_part: "üç" fractional_part: "beş" }

    Turkish writes a decimal comma. A dot followed by one, two or four or more digits is also read as a decimal
    point (English style, common in generated text); a dot followed by exactly three digits groups thousands.

    Args:
        cardinal: CardinalFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, cardinal: GraphFst, deterministic: bool = True):
        super().__init__(name="decimal", kind="classify", deterministic=deterministic)

        fractional = get_fractional_graph(cardinal)
        dot_fraction_digits = pynini.union(NEMO_DIGIT, NEMO_DIGIT**2, NEMO_DIGIT**4 + pynini.closure(NEMO_DIGIT))
        plain_integer = ((NEMO_DIGIT - "0") + pynini.closure(NEMO_DIGIT) | "0") @ cardinal.graph

        integer_part = pynutil.insert('integer_part: "') + cardinal.graph + pynutil.insert('"')
        plain_integer_part = pynutil.insert('integer_part: "') + plain_integer + pynutil.insert('"')

        def fractional_part(digits: "pynini.FstLike") -> "pynini.FstLike":
            spoken = digits @ fractional
            spoken |= attach_suffix(spoken)
            return pynutil.insert(' fractional_part: "') + spoken + pynutil.insert('"')

        comma = integer_part + pynutil.delete(",") + fractional_part(pynini.closure(NEMO_DIGIT, 1))
        dot = plain_integer_part + pynutil.delete(".") + fractional_part(dot_fraction_digits)

        # ",5" after a non-zero integer is "buçuk": "2,5" -> "iki buçuk", "%2,5'luk" -> "yüzde iki buçukluk"
        nonzero = (pynini.closure(NEMO_DIGIT | ".", 1) - "0") @ cardinal.graph
        half = (
            nonzero + pynutil.delete(pynini.union(",", ".") + "5") + pynutil.insert(NEMO_SPACE + "buçuk")
        ).optimize()
        half = pynutil.insert('integer_part: "') + (half | attach_suffix(half)) + pynutil.insert('"')

        self.final_graph_wo_negative = (
            half | pynutil.add_weight(comma, 0.01) | pynutil.add_weight(dot, 0.02)
        ).optimize()

        optional_minus = pynini.closure(pynutil.insert("negative: ") + pynini.cross("-", '"true" '), 0, 1)
        self.final_graph = optional_minus + self.final_graph_wo_negative
        self.fst = self.add_tokens(self.final_graph).optimize()
