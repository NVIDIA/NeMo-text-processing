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

from typing import List, Tuple, Union

import pynini

from nemo_text_processing.text_normalization.base.graph_utils import NEMO_SIGMA, TokenFst


class PostProcessingFst(TokenFst):
    """
    Finite state transducer that post-processes an entire sentence after verbalization is complete.

    Applies rules in order: each (input, output, left, right[, mode]) is cdrewrite(cross(input, output), left, right,
    mode=mode), mode "obl" unless given. Each element is a string, a list of strings (unioned) or an Fst, with "" for
    no context. A language passes its rules from its config, or subclasses this and overrides
    get_punct_postprocess_graph.

    Args:
        rules: (input, output, left, right[, mode]) rewrites, applied in order
        weight: weight of the grammar in the post-processor's union
    """

    fields = set()

    def __init__(
        self,
        rules: List[
            Tuple[
                Union[str, List[str], pynini.Fst],
                Union[str, List[str], pynini.Fst],
                Union[str, List[str], pynini.Fst],
                Union[str, List[str], pynini.Fst],
            ]
        ] = (),
        weight: float = 0,
    ):
        super().__init__(name="post_process", weight=weight)
        self.rules = rules
        self.fst = self.get_punct_postprocess_graph()

    def get_punct_postprocess_graph(self) -> pynini.Fst:
        graph = pynini.cdrewrite("", "", "", NEMO_SIGMA)
        for rule in self.rules:
            tau_in, tau_out, left, right, *mode = [pynini.union(*x) if isinstance(x, list) else x for x in rule]
            graph = (
                graph
                @ pynini.cdrewrite(
                    pynini.cross(tau_in, tau_out), left, right, NEMO_SIGMA, mode=mode[0] if mode else "obl"
                )
            ).optimize()
        return graph
