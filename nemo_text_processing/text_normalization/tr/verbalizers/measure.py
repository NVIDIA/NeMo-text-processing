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

from nemo_text_processing.text_normalization.en.graph_utils import (
    NEMO_NOT_QUOTE,
    NEMO_SPACE,
    GraphFst,
    delete_preserve_order,
    delete_space,
)


class MeasureFst(GraphFst):
    """
    Finite state transducer for verbalizing measures, e.g.
        measure { cardinal { integer: "beş" } units: "kilometre" } -> beş kilometre
        measure { units: "yüzde" cardinal { integer: "on sekiz" } preserve_order: true } -> yüzde on sekiz
        measure { morphosyntactic_features: "saatte" cardinal { integer: "yüz yirmi" } units: "kilometre"
            preserve_order: true } -> saatte yüz yirmi kilometre

    The unit first (percent) is tagged with preserve_order; the "per" word first (speeds) carries its feature.

    Args:
        cardinal: CardinalFst verbalizer
        decimal: DecimalFst verbalizer
        fraction: FractionFst verbalizer
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, cardinal: GraphFst, decimal: GraphFst, fraction: GraphFst, deterministic: bool = True):
        super().__init__(name="measure", kind="verbalize", deterministic=deterministic)

        def field(name):
            return (
                pynutil.delete(f"{name}:")
                + delete_space
                + pynutil.delete('"')
                + pynini.closure(NEMO_NOT_QUOTE, 1)
                + pynutil.delete('"')
            )

        space = delete_space + pynutil.insert(NEMO_SPACE)
        # preserve_order is optional here: Sparrowhawk keeps the order but does not print the field
        preserved = delete_space + delete_preserve_order
        number = cardinal.fst | decimal.fst | fraction.fst
        unit = field("units")
        graph = number + space + unit
        graph |= unit + space + number + preserved
        graph |= field("morphosyntactic_features") + space + number + space + unit + preserved
        self.fst = self.delete_tokens(graph).optimize()
