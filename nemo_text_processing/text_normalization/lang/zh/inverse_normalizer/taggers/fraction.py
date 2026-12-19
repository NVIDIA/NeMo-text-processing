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


from pynini.lib import pynutil

from nemo_text_processing.text_normalization.base import Fraction
from nemo_text_processing.text_normalization.base.graph_utils import TokenFst, insert_space


class FractionFst(Fraction):
    """
    Finite state transducer for classifying fraction
        e.g. 二分之一 -> tokens { fraction { denominator: "2" numerator: "1"} }
        e.g. 五又二分之一 -> tokens { fraction { integer_part: "1" denominator: "2" numerator: "1" } }

    Args:
        cardinal: CardinalFst
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [["denominator", "numerator"], ["integer_part", "denominator", "numerator"]]

    def __init__(self, cardinal: TokenFst, weight: float = 0):
        super().__init__(name="fraction", weight=weight)

        graph_cardinal = cardinal.just_cardinals
        integer_component = pynutil.insert('integer_part: "') + graph_cardinal + pynutil.insert('"')
        denominator_component = (
            pynutil.insert('denominator: "') + graph_cardinal + pynutil.delete("分之") + pynutil.insert('"')
        )
        numerator_component = pynutil.insert('numerator: "') + graph_cardinal + pynutil.insert('"')

        graph_only_fraction = denominator_component + insert_space + numerator_component
        graph_fraction_with_int = integer_component + pynutil.delete("又") + insert_space + graph_only_fraction

        graph_fraction = graph_only_fraction | graph_fraction_with_int

        final_graph = self.add_tokens(graph_fraction)
        self.fst = final_graph.optimize()
