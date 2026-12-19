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

from nemo_text_processing.text_normalization.base import Measure
from nemo_text_processing.text_normalization.base.graph_utils import (
    TokenFst,
    convert_space,
    delete_extra_space,
    get_abs_path,
)
from nemo_text_processing.text_normalization.lang.vi.graph_utils import delete_space


class MeasureFst(Measure):
    """
    Finite state transducer for classifying measure
        e.g. trừ mười hai ki lô gam -> measure { negative: "true" cardinal { integer: "12" } units: "kg" }

    Args:
        cardinal: CardinalFst
        decimal: DecimalFst
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [["cardinal", "units"], ["cardinal", "units", "fractional_part"], ["decimal", "units"]]

    def __init__(self, cardinal: TokenFst, decimal: TokenFst, weight: float = 0):
        super().__init__(name="measure", weight=weight)

        cardinal_graph = cardinal.graph_no_exception

        graph_digit = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.vi.inverse_normalizer", "data/numbers/digit.tsv"
            )
        )
        graph_four = pynini.cross("tư", "4")
        graph_one = pynini.cross("mốt", "1")
        graph_half = pynini.cross("rưỡi", "5")

        graph_unit = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.vi.inverse_normalizer", "data/measurements.tsv")
        )
        graph_unit_singular = pynini.invert(graph_unit)  # singular -> abbr

        optional_graph_negative = pynini.closure(
            pynutil.insert("negative: ") + pynini.cross(pynini.union("âm", "trừ"), '"true"') + delete_extra_space,
            0,
            1,
        )

        unit_singular = graph_unit_singular @ convert_space
        unit_misc = (
            pynutil.insert("/")
            + pynutil.delete("trên")
            + pynini.closure(delete_space)
            + (graph_unit_singular @ convert_space)
        )

        unit_singular = (
            pynutil.insert('units: "')
            + pynini.union(
                unit_singular,
                unit_misc,
                pynutil.add_weight(unit_singular + pynini.closure(delete_space) + unit_misc, 0.01),
            )
            + pynutil.insert('"')
        )

        subgraph_decimal = (
            pynutil.insert("decimal { ")
            + optional_graph_negative
            + decimal.final_graph_wo_negative
            + pynutil.insert(" }")
            + delete_extra_space
            + unit_singular
        )

        subgraph_cardinal = (
            pynutil.insert("cardinal { ")
            + optional_graph_negative
            + pynutil.insert('integer: "')
            + cardinal_graph
            + pynutil.insert('"')
            + pynutil.insert(" }")
            + delete_extra_space
            + unit_singular
        )
        fraction_graph = (
            delete_extra_space
            + pynutil.insert('fractional_part: "')
            + pynini.union(graph_digit, graph_half, graph_one, graph_four)
            + pynutil.insert('"')
        )

        subgraph_cardinal = pynini.union(
            subgraph_cardinal,
            (
                pynutil.insert("cardinal { ")
                + optional_graph_negative
                + pynutil.insert('integer: "')
                + cardinal_graph
                + pynutil.insert('" }')
                + delete_extra_space
                + unit_singular
                + fraction_graph
            ),
        )
        final_graph = pynini.union(subgraph_decimal, subgraph_cardinal)
        final_graph = self.add_tokens(final_graph)
        self.fst = final_graph.optimize()
