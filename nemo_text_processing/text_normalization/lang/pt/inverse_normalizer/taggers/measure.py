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

from nemo_text_processing.text_normalization.base import Measure
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_SIGMA,
    TokenFst,
    convert_space,
    delete_extra_space,
    delete_space,
    get_abs_path,
)


class MeasureFst(Measure):
    """
    Finite state transducer for classifying measure
        e.g. menos doze quilogramas -> measure { cardinal { negative: "true" integer: "12" } units: "kg" }

    Args:
        cardinal: CardinalFst
        decimal: DecimalFst
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [["cardinal", "units"], ["decimal", "units"]]

    def __init__(self, cardinal: TokenFst, decimal: TokenFst, weight: float = 0):
        super().__init__(name="measure", weight=weight)

        cardinal_graph = cardinal.graph_no_exception

        graph_unit_singular = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.pt.inverse_normalizer", "data/measurements_singular.tsv"
            )
        ).invert()
        graph_unit_plural = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.pt.inverse_normalizer", "data/measurements_plural.tsv"
            )
        ).invert()

        optional_graph_negative = pynini.closure(
            pynutil.insert("negative: ") + pynini.cross("menos", "\"true\"") + delete_extra_space, 0, 1
        )

        unit_singular = graph_unit_singular @ convert_space
        unit_plural = graph_unit_plural @ convert_space
        unit_misc = (
            pynutil.insert("/")
            + pynutil.delete("por")
            + pynini.closure(delete_space)
            + (graph_unit_singular @ convert_space)
        )

        unit_singular = (
            pynutil.insert("units: \"")
            + (
                unit_singular
                | unit_misc
                | pynutil.add_weight(unit_singular + pynini.closure(delete_space) + unit_misc, 0.01)
            )
            + pynutil.insert("\"")
        )
        unit_plural = (
            pynutil.insert("units: \"")
            + (
                unit_plural
                | unit_misc
                | pynutil.add_weight(unit_plural + pynini.closure(delete_space) + unit_misc, 0.01)
            )
            + pynutil.insert("\"")
        )

        subgraph_decimal = (
            pynutil.insert("decimal { ")
            + optional_graph_negative
            + decimal.final_graph_wo_negative
            + pynutil.insert(" }")
            + delete_extra_space
            + unit_plural
        )
        subgraph_cardinal = (
            pynutil.insert("cardinal { ")
            + optional_graph_negative
            + pynutil.insert("integer: \"")
            + ((NEMO_SIGMA - "um" - "uma") @ cardinal_graph)
            + pynutil.insert("\"")
            + pynutil.insert(" }")
            + delete_extra_space
            + unit_plural
        )
        subgraph_cardinal |= (
            pynutil.insert("cardinal { ")
            + optional_graph_negative
            + pynutil.insert("integer: \"")
            + (pynini.cross("um", "1") | pynini.cross("uma", "1"))
            + pynutil.insert("\"")
            + pynutil.insert(" }")
            + delete_extra_space
            + unit_singular
        )

        final_graph = subgraph_decimal | subgraph_cardinal
        final_graph = self.add_tokens(final_graph)
        self.fst = final_graph.optimize()
