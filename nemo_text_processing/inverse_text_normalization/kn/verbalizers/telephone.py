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

from nemo_text_processing.inverse_text_normalization.kn.graph_utils import GraphFst, delete_field, delete_space


class TelephoneFst(GraphFst):
    """
    Finite state transducer for verbalizing telephone numbers and codes, e.g.
        telephone { country_code: "+೯೧" number_part: "೯೮೭೬೫೪೩೨೧೦" } -> +೯೧ ೯೮೭೬೫೪೩೨೧೦
    """

    def __init__(self):
        super().__init__(name="telephone", kind="verbalize")

        def leading(name: str) -> pynini.FstLike:
            return pynini.closure(delete_field(name) + delete_space + pynutil.insert(" "), 0, 1)

        graph = leading("extension") + leading("country_code") + delete_field("number_part")
        self.fst = self.delete_tokens(graph).optimize()
