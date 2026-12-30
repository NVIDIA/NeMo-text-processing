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

from nemo_text_processing.inverse_text_normalization.kn.graph_utils import (
    NEMO_NOT_QUOTE,
    GraphFst,
    delete_field,
    delete_space,
)


class MeasureFst(GraphFst):
    """
    Finite state transducer for verbalizing measures, e.g.
        measure { cardinal { integer: "೫" } units: "km" } -> ೫ km
        measure { cardinal { integer: "೫೦" } units: "%" } -> ೫೦%

    Args:
        cardinal: CardinalFst
        decimal: DecimalFst
    """

    def __init__(self, cardinal: GraphFst, decimal: GraphFst):
        super().__init__(name="measure", kind="verbalize")
        attached = pynini.union("%", "°", "°C", "°F")
        value = cardinal.fst | decimal.fst
        units = delete_field("units", attached) | pynutil.insert(" ") + delete_field(
            "units", pynini.difference(pynini.closure(NEMO_NOT_QUOTE, 1), attached)
        )
        self.fst = self.delete_tokens(value + delete_space + units).optimize()
