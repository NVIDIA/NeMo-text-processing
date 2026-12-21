# Copyright (c) 2021, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

from nemo_text_processing.inverse_text_normalization.de.graph_utils import (
    NEMO_CHAR,
    NEMO_DIGIT,
    NEMO_SIGMA,
    GraphFst,
    delete_space,
    insert_space,
)
from nemo_text_processing.inverse_text_normalization.de.utils import get_abs_path, load_labels


class TimeFst(GraphFst):
    """
    Finite state transducer for verbalizing time,
        e.g. time { hours: "8" } -> 8:00 Uhr
        e.g. time { hours: "8" minutes: "30" } -> 8:30 Uhr
        e.g. time { hours: "8" minutes: "30" seconds: "10" } -> 8:30:10 Uhr
        e.g. time { hours: "14" minutes: "31" zone: "UTC-5" } -> 14:31 Uhr UTC-5
        e.g. time { hours: "11" minutes: "30" suffix: "nachts" } -> 23:30 Uhr
        e.g. time { morphosyntactic_features: "bis" hours: "17" suffix: "nachmittags" } -> bis 17:00 Uhr
    """

    def __init__(self):
        super().__init__(name="time", kind="verbalize")

        add_leading_zero_to_double_digit = (NEMO_DIGIT + NEMO_DIGIT) | (pynutil.insert("0") + NEMO_DIGIT)

        graph_hours_component = (
            pynutil.delete("hours:")
            + delete_space
            + pynutil.delete('"')
            + pynini.closure(NEMO_DIGIT, 1, 2)
            + pynutil.delete('"')
        )

        graph_hours_solo = graph_hours_component + pynutil.insert(":00")

        graph_minutes = (
            pynutil.delete("minutes:")
            + delete_space
            + pynutil.delete('"')
            + (pynini.closure(NEMO_DIGIT, 1, 2) @ add_leading_zero_to_double_digit)
            + pynutil.delete('"')
        )

        graph_seconds = (
            pynutil.delete("seconds:")
            + delete_space
            + pynutil.delete('"')
            + (pynini.closure(NEMO_DIGIT, 1, 2) @ add_leading_zero_to_double_digit)
            + pynutil.delete('"')
        )

        graph_hms = (
            graph_hours_component
            + delete_space
            + pynutil.insert(":")
            + graph_minutes
            + delete_space
            + pynutil.insert(":")
            + graph_seconds
        )
        graph_hm = graph_hours_component + delete_space + pynutil.insert(":") + graph_minutes
        graph_hs = (
            graph_hours_component
            + delete_space
            + pynutil.insert(":")
            + pynutil.insert("00")
            + pynutil.insert(":")
            + graph_seconds
        )

        graph_base_time = graph_hours_solo | graph_hms | graph_hm | graph_hs

        zone = (
            delete_space
            + insert_space
            + pynutil.delete("zone:")
            + delete_space
            + pynutil.delete('"')
            + pynini.closure(NEMO_CHAR - " ", 1)
            + pynutil.delete('"')
        )
        optional_zone = pynini.closure(zone, 0, 1)

        # e.g. "ein uhr nachmittags" -> 13:00, but "ein uhr nachts" -> 1:00; suffixes without a mapping are only deleted
        suffixes = [row[0] for row in load_labels(get_abs_path("data/time/postpositions.tsv"))]
        hour_to_24h = load_labels(get_abs_path("data/time/hour_to_24h.tsv"))
        am_pm_conversion_graphs = []
        for suffix in suffixes:
            mapping = [(hour, hour_24) for period, hour, hour_24 in hour_to_24h if period == suffix]
            graph_time_with_suffix = graph_base_time
            if mapping:
                graph_time_with_suffix @= pynini.cdrewrite(pynini.string_map(mapping), "[BOS]", ":", NEMO_SIGMA)
            graph_suffix = pynutil.delete("suffix:") + delete_space + pynutil.delete(f'"{suffix}"')
            am_pm_conversion_graphs.append(graph_time_with_suffix + delete_space + graph_suffix)

        graph_am_pm = pynini.union(*am_pm_conversion_graphs)

        hour_words = pynini.string_file(get_abs_path("data/time/hour.tsv"))
        insert_uhr = insert_space + pynutil.insert(pynini.project(hour_words, "output"))

        graph_time = (graph_base_time | graph_am_pm) + insert_uhr + optional_zone

        prep_and_conj = pynini.string_file(get_abs_path("data/time/prep_conj.tsv"))
        graph_prep_or_conj = (
            pynutil.delete("morphosyntactic_features:")
            + delete_space
            + pynutil.delete('"')
            + prep_and_conj
            + pynutil.delete('"')
        )

        graph_time_final = (graph_prep_or_conj + delete_space + insert_space).ques + graph_time
        delete_tokens = self.delete_tokens(graph_time_final)
        self.fst = delete_tokens.optimize()
