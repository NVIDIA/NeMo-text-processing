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

from nemo_text_processing.text_normalization.en.graph_utils import NEMO_DIGIT, NEMO_SPACE, GraphFst
from nemo_text_processing.text_normalization.tr.graph_utils import attach_suffix, name_tokens


class SerialFst(GraphFst):
    """
    Finite state transducer for numbers joined by symbols, emitted as a name token, e.g.
        "3.12.1" -> tokens { name: "üç nokta on iki nokta bir" } (a version)
        "3:2" -> tokens { name: "üçe iki" } (a ratio)
        "12-34-56" -> tokens { name: "on iki, otuz dört, elli altı" } (a code)

    A version has three or more parts and is not a thousands grouping ("1.250.000") nor a date (DateFst wins on
    weight). A ratio has a single digit after the colon, so it does not overlap with a time. Three or more
    dash-separated groups are a code; two are left to RangeFst.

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
            version_written,
            spoken_part + pynini.closure(pynini.cross(".", NEMO_SPACE + "nokta" + NEMO_SPACE) + spoken_part, 2),
        )

        # "3:2" -> "üçe iki": the first number takes the dative, built like a written suffix "3'e"
        to_dative = pynini.compose(
            ((NEMO_DIGIT - "0") + pynini.closure(NEMO_DIGIT, 0, 1)) + pynini.cross(":", "'e"),
            attach_suffix(cardinal.graph),
        )
        ratio = to_dative + pynutil.insert(NEMO_SPACE) + ((NEMO_DIGIT - "0") @ cardinal.graph)

        # three or more dash-separated groups are a code, not a range: "12-34-56", "1234-5678-9012"; groups of up
        # to three digits are read as numbers, longer ones digit by digit
        group = pynini.compose((NEMO_DIGIT - "0") + pynini.closure(NEMO_DIGIT, 0, 2) | "0", cardinal.graph)
        group |= pynini.compose("0" + pynini.closure(NEMO_DIGIT, 1, 2), cardinal.digits)  # leading zero: "05"
        group |= pynini.compose(pynini.closure(NEMO_DIGIT, 4), cardinal.digits)
        chain = group + pynini.closure(pynini.cross("-", "," + NEMO_SPACE) + group, 2)

        self.graph = (version | ratio | chain).optimize()
        self.fst = name_tokens(self.graph).optimize()
