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

from nemo_text_processing.text_normalization.base.graph_utils import NEMO_SIGMA, NEMO_SPACE, NEMO_WHITE_SPACE, TokenFst

# Rewrites applied in order to a sentence before tagging:
# strip whitespace at both ends, then collapse every whitespace run to one space.
PRE_PROCESS = [
    (pynini.closure(NEMO_WHITE_SPACE, 1), "", "[BOS]", ""),
    (pynini.closure(NEMO_WHITE_SPACE, 1), "", "", "[EOS]"),
    (pynini.closure(NEMO_WHITE_SPACE, 1), NEMO_SPACE, "", ""),
]


class PreProcessFst(TokenFst):
    """
    Rewrites a sentence before tagging: the rules of PRE_PROCESS above, applied in order. Each rule is (input, output, left, right[, mode]), compiled as cdrewrite(cross(input,
    output), left, right, mode=mode), mode "obl" unless given; each element is a string, a list of strings (unioned) or
    an Fst, with "" for no context.

    Args:
        lang: unused
        deterministic: if True will provide a single transduction option,
            for False multiple options (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    fields = set()

    def __init__(self, lang: str, deterministic: bool = True, weight: float = 0):
        super().__init__(name="preprocess", deterministic=deterministic, weight=weight)
        graph = pynini.cdrewrite("", "", "", NEMO_SIGMA)
        for rule in PRE_PROCESS:
            tau_in, tau_out, left, right, *mode = [pynini.union(*x) if isinstance(x, list) else x for x in rule]
            graph = (
                graph
                @ pynini.cdrewrite(
                    pynini.cross(tau_in, tau_out), left, right, NEMO_SIGMA, mode=mode[0] if mode else "obl"
                )
            ).optimize()
        self.fst = graph
