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

from nemo_text_processing.text_normalization.en.graph_utils import NEMO_DIGIT, GraphFst
from nemo_text_processing.text_normalization.tr.graph_utils import attach_suffix, name_tokens


class SerialFst(GraphFst):
    """
    Finite state transducer for numbers joined by symbols that are read as words, emitted as name tokens, e.g.
        "3.12.1" -> tokens { name: "üç" } tokens { name: "nokta" } tokens { name: "on" } ... (a version)
        "3:2" -> tokens { name: "üçe" } tokens { name: "iki" } (a ratio)

    A version has three or more parts and is not a thousands grouping ("1.250.000") nor a date (DateFst wins on
    weight). A ratio has a single digit after the colon, so it does not overlap with a time.

    Args:
        cardinal: CardinalFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, cardinal: GraphFst, deterministic: bool = True):
        super().__init__(name="serial", kind="classify", deterministic=deterministic)

        part = (NEMO_DIGIT - "0") + pynini.closure(NEMO_DIGIT) | "0"
        spoken_part = part @ cardinal.graph
        thousands = pynini.closure(NEMO_DIGIT, 1, 3) + pynini.closure("." + NEMO_DIGIT**3, 1)
        version_written = pynini.difference(part + pynini.closure("." + part, 2), thousands)
        version = pynini.compose(
            version_written, spoken_part + pynini.closure(pynini.cross(".", " nokta ") + spoken_part, 2)
        )

        # "3:2" -> "üçe iki": the first number takes the dative, built like a written suffix "3'e"
        to_dative = pynini.compose(
            ((NEMO_DIGIT - "0") + pynini.closure(NEMO_DIGIT, 0, 1)) + pynini.cross(":", "'e"),
            attach_suffix(cardinal.graph),
        )
        ratio = to_dative + pynutil.insert(" ") + ((NEMO_DIGIT - "0") @ cardinal.graph)

        self.graph = (version | ratio).optimize()
        self.fst = name_tokens(self.graph).optimize()
