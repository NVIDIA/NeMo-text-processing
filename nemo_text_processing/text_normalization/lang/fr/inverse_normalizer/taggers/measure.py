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

from nemo_text_processing.text_normalization.base.graph_utils import (
    TokenFst,
    delete_extra_space,
    delete_space,
    get_abs_path,
)
from nemo_text_processing.text_normalization.lang.fr.graph_utils import get_singulars
from nemo_text_processing.text_normalization.base import Measure


class MeasureFst(Measure):
    """
    Finite state transducer for classifying measure. Allows for plural form for unit.
        e.g. moins onze kilogramme -> measure { negative: "true" cardinal { integer: "11" } units: "kg" }
        e.g. trois heures -> measure { cardinal { integer: "3" } units: "h" }
        e.g. demi gramme -> measure { fraction { numerator: "1" denominator: "2" } units: "g" }

    Args:
        cardinal: CardinalFst
        decimal: DecimalFst
        fraction: FractionFst
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [["cardinal", "units"], ["decimal", "units"], ["fraction", "units"]]

    def __init__(self, cardinal: TokenFst, decimal: TokenFst, fraction: TokenFst, weight: float = 0):
        super().__init__(name="measure", weight=weight)

        cardinal_graph = cardinal.graph_no_exception

        graph_prefix = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.fr.inverse_normalizer",
                "data/measurements/magnitudes.tsv",
            )
        )
        graph_unit_singular = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.fr.inverse_normalizer",
                "data/measurements/measurements.tsv",
            )
        )

        unit = get_singulars(graph_unit_singular) | graph_unit_singular
        unit = graph_prefix.ques + unit

        optional_graph_negative = pynini.closure(
            pynutil.insert("negative: ") + pynini.cross("moins", "\"true\"") + delete_extra_space, 0, 1
        )

        unit_misc = (
            pynutil.insert("/") + (pynutil.delete("par") | pynutil.delete("à")) + pynini.closure(delete_space) + unit
        )

        unit = (
            pynutil.insert("units: \"")
            + (unit | unit_misc | pynutil.add_weight(unit + pynini.closure(delete_space) + unit_misc, 0.01))
            + pynutil.insert("\"")
        )

        subgraph_decimal = (
            pynutil.insert("decimal { ")
            + optional_graph_negative
            + decimal.final_graph_wo_negative
            + pynutil.insert(" }")
            + delete_extra_space
            + unit
        )

        subgraph_fraction = (
            pynutil.insert("fraction { ")
            + optional_graph_negative
            + fraction.final_graph_wo_negative
            + pynutil.insert(" }")
            + delete_extra_space
            + unit
        )

        subgraph_cardinal = (
            pynutil.insert("cardinal { ")
            + optional_graph_negative
            + pynutil.insert("integer: \"")
            + cardinal_graph
            + pynutil.insert("\"")
            + pynutil.insert(" }")
            + delete_extra_space
            + unit
        )
        final_graph = subgraph_decimal | subgraph_cardinal | subgraph_fraction
        final_graph = self.add_tokens(final_graph)
        self.fst = final_graph.optimize()
