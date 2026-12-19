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

from nemo_text_processing.text_normalization.base.graph_utils import NEMO_SIGMA, TokenFst, get_abs_path


class PreProcessorFst(TokenFst):
    '''
    Preprocessing of TN:
        1. interjections removal such as '啊, 呃'
        2. fullwidth -> halfwidth char conversion
    好啊 -> 好
    呃对 -> 对
    ：   -> :
    ；   -> ;
    '''

    fields = set()

    def __init__(
        self,
        remove_interjections: bool = True,
        fullwidth_to_halfwidth: bool = True,
        deterministic: bool = True,
        weight: float = 0,
    ):
        super().__init__(name="PreProcessor", deterministic=deterministic, weight=weight)

        graph = pynini.cdrewrite('', '', '', NEMO_SIGMA)

        if remove_interjections:
            remove_interjections_graph = pynutil.delete(
                pynini.string_file(
                    get_abs_path(
                        "nemo_text_processing.text_normalization.lang.zh.normalizer", 'data/denylist/denylist.tsv'
                    )
                )
            )
            graph @= pynini.cdrewrite(remove_interjections_graph, '', '', NEMO_SIGMA)

        if fullwidth_to_halfwidth:
            fullwidth_to_halfwidth_graph = pynini.string_file(
                get_abs_path(
                    "nemo_text_processing.text_normalization.lang.zh.normalizer",
                    'data/char/fullwidth_to_halfwidth.tsv',
                )
            )
            graph @= pynini.cdrewrite(fullwidth_to_halfwidth_graph, '', '', NEMO_SIGMA)

        self.fst = graph.optimize()
