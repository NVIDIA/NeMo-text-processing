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

from nemo_text_processing.text_normalization.base.graph_utils import INPUT_LOWER_CASED, TokenFst, get_abs_path
from nemo_text_processing.text_normalization.base import Time


class TimeFst(Time):
    """
    Finite state transducer for classifying time, e.g.
        "15:52" -> time { hours: "տասնհինգ" minutes: "հիսուներկու" }
    """

    layout = [["hours", "minutes"]]

    def __init__(self, input_case: str = INPUT_LOWER_CASED, deterministic: bool = True, weight: float = 0):
        super().__init__(name="time", deterministic=deterministic, weight=weight)
        hours = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.hy.normalizer", 'data/time/hours.tsv')
        ).invert()
        minutes = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.hy.normalizer", 'data/time/minutes.tsv')
        ).invert()

        graph_hours = pynutil.insert("hours: \"") + hours + pynutil.insert("\"")
        graph_minutes = pynutil.insert(" minutes: \"") + minutes + pynutil.insert("\"")

        final_graph = graph_hours + pynutil.delete(":") + graph_minutes
        final_graph = self.add_tokens(final_graph)
        self.fst = final_graph.optimize()
