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
    delete_extra_space,
    delete_field,
    delete_preserve_order,
    delete_space,
)


class DateFst(GraphFst):
    """
    Finite state transducer for verbalizing dates, e.g.
        date { day: "೧೫" month: "ಆಗಸ್ಟ್" year: "೧೯೪೭" } -> ೧೫ ಆಗಸ್ಟ್ ೧೯೪೭
        date { month: "ಆಗಸ್ಟ್" day: "೧೫" year: "೧೯೪೭" preserve_order: true } -> ಆಗಸ್ಟ್ ೧೫, ೧೯೪೭
    """

    def __init__(self):
        super().__init__(name="date", kind="verbalize")
        day, month, year = (delete_field("day"), delete_field("month"), delete_field("year"))
        ending = pynini.closure(delete_space + delete_field("morphosyntactic_features"), 0, 1)
        graph = pynini.union(
            day + delete_extra_space + month + pynini.closure(delete_extra_space + year + ending, 0, 1),
            month + delete_extra_space + (day | year) + ending,
            month + delete_extra_space + day + pynutil.insert(",") + delete_extra_space + year + ending,
        )
        self.fst = self.delete_tokens(graph + delete_preserve_order).optimize()
