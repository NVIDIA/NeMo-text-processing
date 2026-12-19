# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# Copyright (c) 2024, DIGITAL UMUGANDA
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
# limitations under the License.

import pynini
from pynini.lib import pynutil

from nemo_text_processing.text_normalization.base import Time
from nemo_text_processing.text_normalization.base.graph_utils import TokenFst, get_abs_path


class TimeFst(Time):

    layout = [["hours", "minutes"]]

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="time", deterministic=deterministic, weight=weight)

        hours = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.rw.normalizer", "data/time/hours.tsv")
        )

        minutes = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.rw.normalizer", "data/time/minutes.tsv")
        )

        final_graph = (
            pynutil.insert("hours:\"")
            + hours
            + pynutil.insert("\"")
            + pynutil.delete(":")
            + pynutil.insert(" minutes:\"")
            + minutes
            + pynutil.insert("\"")
        )
        final_graph = self.add_tokens(final_graph)

        self.fst = final_graph.optimize()
