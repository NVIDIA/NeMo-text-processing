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

from nemo_text_processing.text_normalization.en.graph_utils import (
    NEMO_NOT_QUOTE,
    NEMO_SPACE,
    GraphFst,
    delete_preserve_order,
    delete_space,
)


class DateFst(GraphFst):
    """
    Finite state transducer for verbalizing dates, e.g.
        date { day: "on dört" month: "mart" year: "bin dokuz yüz seksen sekiz" preserve_order: true }
            -> on dört mart bin dokuz yüz seksen sekiz

    Args:
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, deterministic: bool = True):
        super().__init__(name="date", kind="verbalize", deterministic=deterministic)

        def field(name):
            return (
                pynutil.delete(f"{name}:")
                + delete_space
                + pynutil.delete('"')
                + pynini.closure(NEMO_NOT_QUOTE, 1)
                + pynutil.delete('"')
            )

        space = delete_space + pynutil.insert(NEMO_SPACE)
        graph = field("day") + space + field("month") + pynini.closure(space + field("year"), 0, 1)
        graph |= field("month") + space + field("year")
        self.fst = self.delete_tokens(graph + delete_preserve_order).optimize()
