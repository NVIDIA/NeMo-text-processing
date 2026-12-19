# Copyright (c) 2026 NVIDIA CORPORATION.  All rights reserved.
# Copyright 2015 and onwards Google, Inc.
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

import pynini

from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_NON_BREAKING_SPACE,
    NEMO_NOT_SPACE,
    NEMO_SIGMA,
    NEMO_SPACE,
    NEMO_WHITE_SPACE,
    TokenFst,
)

# Rewrites applied in order to a sentence before tagging: strip whitespace at both ends, collapse every whitespace run
# to one space, then optionally insert a non-breaking space between any two non-space characters, so tokens written
# without spaces can be joined by the tagger's whitespace join. A non-breaking space, not a space, so the inserted
# separator is not read as part of a class that accepts spaces (e.g. "123000012" as telephone "12 300 0012").
PRE_PROCESS = [
    (pynini.closure(NEMO_WHITE_SPACE, 1), "", "[BOS]", ""),
    (pynini.closure(NEMO_WHITE_SPACE, 1), "", "", "[EOS]"),
    (pynini.closure(NEMO_WHITE_SPACE, 1), NEMO_SPACE, "", ""),
    ("", NEMO_NON_BREAKING_SPACE, NEMO_NOT_SPACE, NEMO_NOT_SPACE, "opt"),
]


class PreProcessFst(TokenFst):
    """
    Rewrites a Japanese sentence before tagging: the rules of PRE_PROCESS above, applied in order. Each rule is (input,
    output, left, right[, mode]), compiled as cdrewrite(cross(input, output), left, right, mode=mode), mode "obl" unless
    given.

    Args:
        deterministic: if True will provide a single transduction option,
            for False multiple options (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    fields = set()

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="preprocess", deterministic=deterministic, weight=weight)
        graph = pynini.cdrewrite("", "", "", NEMO_SIGMA)
        for rule in PRE_PROCESS:
            tau_in, tau_out, left, right, *mode = rule
            graph = (
                graph
                @ pynini.cdrewrite(
                    pynini.cross(tau_in, tau_out), left, right, NEMO_SIGMA, mode=mode[0] if mode else "obl"
                )
            ).optimize()
        self.fst = graph
