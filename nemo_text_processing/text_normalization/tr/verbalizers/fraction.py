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

from nemo_text_processing.text_normalization.en.graph_utils import (
    NEMO_NOT_QUOTE,
    GraphFst,
    delete_preserve_order,
    delete_space,
)


class FractionFst(GraphFst):
    """
    Finite state transducer for verbalizing fractions, e.g.
        fraction { integer_part: "iki" denominator: "ikide" numerator: "bir" preserve_order: true } -> iki tam ikide bir
        fraction { numerator: "yedi" denominator: "bölü üç yüz altmış beş" } -> yedi bölü üç yüz altmış beş

    Args:
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, deterministic: bool = True):
        super().__init__(name="fraction", kind="verbalize", deterministic=deterministic)

        def field(name):
            return (
                pynutil.delete(f"{name}:")
                + delete_space
                + pynutil.delete('"')
                + pynini.closure(NEMO_NOT_QUOTE, 1)
                + pynutil.delete('"')
            )

        integer = pynini.closure(field("integer_part") + delete_space + pynutil.insert(" tam "), 0, 1)
        denominator_first = field("denominator") + delete_space + pynutil.insert(" ") + field("numerator")
        numerator_first = field("numerator") + delete_space + pynutil.insert(" ") + field("denominator")
        graph = integer + (denominator_first | numerator_first) + delete_preserve_order
        self.fst = self.delete_tokens(graph).optimize()
