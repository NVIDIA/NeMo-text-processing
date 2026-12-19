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

from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_DIGIT_ARABIC,
    TokenFst,
    convert_space,
    get_abs_path,
    insert_space,
)
from nemo_text_processing.text_normalization.base import Time


class TimeFst(Time):
    """
    Finite state transducer for classifying time, e.g.
        "02:15 Uhr est" -> time { hours: "2" minutes: "15" zone: "e s t"}
        "2 Uhr" -> time { hours: "2" }
        "09:00 Uhr" -> time { hours: "2" }
        "02:15:10 Uhr" -> time { hours: "2" minutes: "15" seconds: "10"}

    Args:
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["hours"],
        ["hours", "minutes"],
        ["hours", "minutes", "seconds", "preserve_order"],
        ["hours", "minutes", "seconds", "zone", "preserve_order"],
        ["hours", "minutes", "zone"],
        ["hours", "zone"],
    ]

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="time", deterministic=deterministic, weight=weight)

        final_suffix = pynutil.delete(" ") + pynutil.delete("Uhr") | pynutil.delete("uhr")
        time_zone_graph = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.de.normalizer", "data/time/time_zone.tsv")
        )

        labels_hour = [str(x) for x in range(0, 25)]
        labels_minute_single = [str(x) for x in range(1, 10)]
        labels_minute_double = [str(x) for x in range(10, 60)]

        delete_leading_zero_to_double_digit = (
            pynutil.delete("0").ques | (NEMO_DIGIT_ARABIC - "0")
        ) + NEMO_DIGIT_ARABIC

        graph_hour = pynini.union(*labels_hour)

        graph_minute_single = pynini.union(*labels_minute_single)
        graph_minute_double = pynini.union(*labels_minute_double)

        final_graph_hour_only = pynutil.insert('hours: "') + graph_hour + pynutil.insert('"')
        final_graph_hour = (
            pynutil.insert('hours: "') + delete_leading_zero_to_double_digit @ graph_hour + pynutil.insert('"')
        )
        final_graph_minute = (
            pynutil.insert('minutes: "')
            + (pynutil.delete("0") + graph_minute_single | graph_minute_double)
            + pynutil.insert('"')
        )
        final_graph_second = (
            pynutil.insert('seconds: "')
            + (pynutil.delete("0") + graph_minute_single | graph_minute_double)
            + pynutil.insert('"')
        )
        final_time_zone_optional = pynini.closure(
            pynini.accep(" ") + pynutil.insert('zone: "') + time_zone_graph @ convert_space + pynutil.insert('"'),
            0,
            1,
        )

        # Accepts the following formats:  02:30 Uhr, 02.30 Uhr, 2:30 Uhr, 2.30 Uhr
        graph_hm = (
            final_graph_hour
            + (pynutil.delete(":") | pynutil.delete("."))
            + (pynutil.delete("00") | (insert_space + final_graph_minute))
            + final_suffix
            + final_time_zone_optional
        )

        # 10:30:05 Uhr,
        graph_hms = (
            final_graph_hour
            + pynutil.delete(":")
            + (pynini.cross("00", ' minutes: "0"') | (insert_space + final_graph_minute))
            + pynutil.delete(":")
            + (pynini.cross("00", ' seconds: "0"') | (insert_space + final_graph_second))
            + final_suffix
            + final_time_zone_optional
            + pynutil.insert(" preserve_order: true")
        )

        # 2 Uhr est
        graph_h = final_graph_hour_only + final_suffix + final_time_zone_optional
        final_graph = (graph_hm | graph_h | graph_hms).optimize()
        final_graph = self.add_tokens(final_graph)
        self.fst = final_graph.optimize()
