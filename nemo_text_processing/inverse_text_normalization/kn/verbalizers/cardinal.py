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

from nemo_text_processing.inverse_text_normalization.kn.graph_utils import (
    GraphFst,
    delete_field,
    delete_space,
)


class CardinalFst(GraphFst):
    """
    Finite state transducer for verbalizing cardinals, e.g.
        cardinal { negative: "-" integer: "೧೨೩" } -> -೧೨೩
        cardinal { integer: "೧೦" morphosyntactic_features: "ರಲ್ಲಿ" } -> ೧೦ರಲ್ಲಿ
    """

    def __init__(self):
        super().__init__(name="cardinal", kind="verbalize")
        self.optional_sign = pynini.closure(delete_field("negative") + delete_space, 0, 1)
        self.numbers = delete_field("integer")
        ending = pynini.closure(delete_space + delete_field("morphosyntactic_features"), 0, 1)
        self.fst = self.delete_tokens(self.optional_sign + self.numbers + ending).optimize()
