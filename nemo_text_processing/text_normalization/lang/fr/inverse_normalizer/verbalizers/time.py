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

from nemo_text_processing.text_normalization.base import Time
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_DIGIT_ARABIC,
    TokenFst,
    delete_double_quote,
    delete_extra_space,
    delete_space,
    get_abs_path,
)


class TimeFst(Time):
    """
    Finite state transducer for verbalizing time, e.g.
        time { hours: "8" minutes: "30" suffix: "du matin"} -> 8 h 30
        time { hours: "8" minutes: "30" } -> 8 h 30
        time { hours: "8" minutes: "30" suffix: "du soir"} -> 20 h 30
    """

    layout = [["hours"], ["hours", "minutes"], ["hours", "minutes", "suffix"], ["hours", "suffix"]]

    def __init__(self, weight: float = 0):
        super().__init__(name="time", weight=weight)

        hour_to_night = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.fr.inverse_normalizer", "data/time/hour_to_night.tsv"
            )
        )

        day_suffixes = pynutil.delete("suffix: \"am\"")
        night_suffixes = pynutil.delete("suffix: \"pm\"")

        hour = (
            pynutil.delete("hours:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_DIGIT_ARABIC, 1, 2)
            + delete_double_quote
        )
        minute = (
            pynutil.delete("minutes:")
            + delete_extra_space
            + delete_double_quote
            + pynini.closure(NEMO_DIGIT_ARABIC, 1, 2)
            + delete_double_quote
        )

        graph = (
            hour
            + delete_extra_space
            + pynutil.insert("h")
            + minute.ques
            + pynini.closure(delete_space)
            + day_suffixes.ques
        )

        graph |= (
            hour @ hour_to_night
            + delete_extra_space
            + pynutil.insert("h")
            + minute.ques
            + pynini.closure(delete_space)
            + night_suffixes
        )
        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
