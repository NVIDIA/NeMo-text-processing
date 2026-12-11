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

from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_NOT_QUOTE,
    TokenFst,
    delete_double_quote,
    delete_space,
)


class DateFst(TokenFst):
    """
    Finite state transducer for verbalizing date e.g.
    date { year: "二千二十四" month: "三" day: "四" } -> 二千二十四年三月四日

    """

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="date", deterministic=deterministic, weight=weight)

        era_component = pynutil.delete("era: \"") + pynini.closure(NEMO_NOT_QUOTE) + delete_double_quote
        year_component = pynutil.delete("year: \"") + pynini.closure(NEMO_NOT_QUOTE) + delete_double_quote
        month_component = pynutil.delete("month: \"") + pynini.closure(NEMO_NOT_QUOTE) + delete_double_quote
        day_component = pynutil.delete("day: \"") + pynini.closure(NEMO_NOT_QUOTE) + delete_double_quote
        week_component = (
            pynutil.delete("weekday: \"")
            + pynini.closure(delete_space)
            + pynini.closure(NEMO_NOT_QUOTE)
            + pynini.closure(delete_space)
            + delete_double_quote
        )

        graph_basic_date = (
            pynini.closure(era_component + pynini.closure(delete_space), 0, 1)
            + pynini.closure(year_component + pynini.closure(delete_space), 0, 1)
            + pynini.closure(month_component + pynini.closure(delete_space), 0, 1)
            + pynini.closure(day_component, 0, 1)
            + pynini.closure((pynini.closure(delete_space) + week_component) | (week_component), 0, 1)
        ) | month_component + pynini.closure(delete_space) + week_component

        final_graph = graph_basic_date

        delete_tokens = self.delete_tokens(final_graph)
        self.fst = delete_tokens.optimize()
