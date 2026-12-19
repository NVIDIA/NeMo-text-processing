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

from nemo_text_processing.text_normalization.base import Ordinal
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_DIGIT_ARABIC,
    TokenFst,
    get_abs_path,
    load_labels,
)


class OrdinalFst(Ordinal):
    """
    Finite state transducer for classifying Vietnamese ordinals, e.g.
        thứ 1 -> ordinal { integer: "nhất" }
        thứ 4 -> ordinal { integer: "tư" }
        thứ 15 -> ordinal { integer: "mười lăm" }
    Args:
        cardinal: CardinalFst for number conversion
        deterministic: if True will provide a single transduction option,
            for False multiple options (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [["integer"]]

    def __init__(self, cardinal, deterministic: bool = True, weight: float = 0):
        super().__init__(name="ordinal", deterministic=deterministic, weight=weight)

        prefix = "thứ "
        number_pattern = pynini.closure(NEMO_DIGIT_ARABIC, 1)

        ordinal_exceptions = {
            row[0]: row[1]
            for row in load_labels(
                get_abs_path(
                    "nemo_text_processing.text_normalization.lang.vi.normalizer", "data/ordinal/ordinal_exceptions.tsv"
                )
            )
        }

        exception_patterns = []
        for digit, word in ordinal_exceptions.items():
            exception_patterns.append(pynini.cross(digit, word))

        exception_graph = pynini.union(*exception_patterns) if exception_patterns else None

        combined_graph = cardinal.graph
        if exception_graph:
            if deterministic:
                # Prefer ordinal exceptions over cardinal readings in every decoder.
                exception_graph = pynutil.add_weight(exception_graph, -0.0001)
            combined_graph = pynini.union(exception_graph, cardinal.graph)

        self.graph = (
            pynutil.delete(prefix)
            + pynutil.insert("integer: \"")
            + pynini.compose(number_pattern, combined_graph)
            + pynutil.insert("\"")
        )

        self.fst = self.add_tokens(self.graph).optimize()
