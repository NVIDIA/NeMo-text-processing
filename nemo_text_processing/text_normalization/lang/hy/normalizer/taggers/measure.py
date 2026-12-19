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

from nemo_text_processing.text_normalization.base import Measure
from nemo_text_processing.text_normalization.base.graph_utils import (
    INPUT_LOWER_CASED,
    NEMO_SIGMA,
    TO_LOWER,
    TokenFst,
    delete_extra_space,
    get_abs_path,
    insert_space,
)


class MeasureFst(Measure):
    """
    Finite state transducer for classifying measure
        e.g. 52 կգ -> measure { cardinal { integer: "հիսուներկու" } units: "կիլոգրամ" }

    Args:
        cardinal: CardinalFst
        decimal: DecimalFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        input_case: accepting either "lower_cased" or "cased" input.
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [["cardinal", "units"], ["decimal", "units"]]

    def __init__(
        self,
        cardinal: TokenFst,
        decimal: TokenFst,
        input_case: str = INPUT_LOWER_CASED,
        deterministic: bool = True,
        weight: float = 0,
    ):
        super().__init__(name="measure", deterministic=deterministic, weight=weight)

        cardinal_graph = cardinal.all_nums_no_tokens

        casing_graph = pynini.closure(TO_LOWER | NEMO_SIGMA)

        graph_measurements_unit = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.hy.normalizer", "data/measurements.tsv")
        )
        graph_measurements_unit = pynini.compose(casing_graph, graph_measurements_unit)

        graph_measurements_dates_unit = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.hy.normalizer", "data/measurement_dates.tsv")
        )
        graph_measurements_dates_unit = pynini.compose(casing_graph, graph_measurements_dates_unit)

        measurements_unit = pynutil.insert("units: \"") + graph_measurements_unit + pynutil.insert("\"")

        measurements_dates_unit = pynutil.insert("units: \"") + graph_measurements_dates_unit + pynutil.insert("\"")

        subgraph_decimal = (
            pynutil.insert("decimal { ")
            + decimal.final_graph_wo_negative
            + pynutil.insert(" }")
            + pynini.closure(delete_extra_space, 0, 1)
            + measurements_unit
        )

        subgraph_cardinal = (
            pynutil.insert("cardinal { ")
            + pynutil.insert("integer: \"")
            + cardinal_graph
            + pynutil.insert("\"")
            + pynutil.insert(" }")
            + pynini.closure(delete_extra_space, 0, 1)
            + measurements_unit
        )

        subgraph_cardinal_dates = (
            pynutil.insert("cardinal { ")
            + pynutil.insert("integer: \"")
            + cardinal_graph
            + pynutil.insert("\"")
            + pynutil.insert(" }")
            + pynini.closure(delete_extra_space, 0, 1)
            + measurements_dates_unit
        )

        subgraph_cardinal_dates |= (
            pynutil.insert("cardinal { ")
            + pynutil.insert("integer: \"")
            + cardinal_graph
            + pynutil.insert("ից")
            + pynutil.delete("-")
            + insert_space
            + cardinal_graph
            + pynutil.insert("\"")
            + pynutil.insert(" }")
            + pynini.closure(delete_extra_space, 0, 1)
            + measurements_dates_unit
        )

        final_graph = subgraph_decimal | subgraph_cardinal | subgraph_cardinal_dates
        final_graph = self.add_tokens(final_graph)
        self.fst = final_graph.optimize()
