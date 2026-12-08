# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from nemo_text_processing.inverse_text_normalization.te.graph_utils import GraphFst, delete_extra_space, delete_space
from nemo_text_processing.inverse_text_normalization.te.utils import get_abs_path


class FractionFst(GraphFst):
    """
    Finite state transducer for classifying Telugu fractions.

    Args:
        cardinal: Cardinal number finite state transducer.
    """

    def __init__(self, cardinal: GraphFst):
        super().__init__(name="fraction", kind="classify")

        cardinal_graph = cardinal.graph_no_exception

        special_fractions = pynini.string_file(get_abs_path("data/fraction/special_fractions.tsv")).optimize()

        spoken_mixed_fractions = pynini.string_file(
            get_abs_path("data/fraction/spoken_mixed_fractions.tsv")
        ).optimize()

        fraction_connectors = pynini.string_file(get_abs_path("data/fraction/fraction_connectors.tsv")).optimize()

        mixed_fraction_connectors = pynini.string_file(
            get_abs_path("data/fraction/mixed_fraction_connectors.tsv")
        ).optimize()

        integer = pynutil.insert('integer_part: "') + cardinal_graph + pynutil.insert('"')

        numerator = pynutil.insert('numerator: "') + cardinal_graph + pynutil.insert('"')

        denominator = pynutil.insert(' denominator: "') + cardinal_graph + pynutil.insert('"')

        delete_bai = delete_extra_space + pynutil.delete(fraction_connectors) + delete_space

        delete_mariyu = delete_extra_space + pynutil.delete(mixed_fraction_connectors) + delete_space

        graph_fraction = numerator + delete_bai + denominator

        graph_special = special_fractions @ graph_fraction

        graph_fraction_component = graph_fraction | graph_special

        graph_mixed_fraction = integer + delete_mariyu + pynutil.insert(" ") + graph_fraction_component

        graph_spoken_mixed = spoken_mixed_fractions @ graph_mixed_fraction

        graph = pynini.union(
            graph_fraction,
            graph_special,
            graph_mixed_fraction,
            graph_spoken_mixed,
        ).optimize()

        self.fst = self.add_tokens(graph).optimize()
