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

from nemo_text_processing.text_normalization.base import Time
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_NOT_QUOTE,
    NEMO_SIGMA,
    NEMO_SPACE,
    TokenFst,
    delete_double_quote,
    delete_extra_space,
    delete_field,
    delete_space,
    insert_space,
)


class TimeFst(Time):
    """
    Finite state transducer for verbalizing time, e.g.
        time { hours: "tolv" minutes: "trettio" suffix: "förmiddag" zone: "e s t" } -> tolv trettio förmiddag e s t
        time { hours: "tolv" } -> tolv

    Args:
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["hours"],
        ["hours", "minutes"],
        ["hours", "minutes", "preserve_order"],
        ["hours", "minutes", "seconds"],
        ["hours", "minutes", "seconds", "preserve_order"],
        ["hours", "minutes", "seconds", "suffix"],
        ["hours", "minutes", "seconds", "suffix", "preserve_order"],
        ["hours", "minutes", "seconds", "suffix", "zone"],
        ["hours", "minutes", "seconds", "zone"],
        ["hours", "minutes", "seconds", "zone", "preserve_order"],
        ["hours", "minutes", "suffix"],
        ["hours", "minutes", "suffix", "preserve_order"],
        ["hours", "minutes", "suffix", "zone"],
        ["hours", "minutes", "zone"],
        ["hours", "minutes", "zone", "preserve_order"],
        ["hours", "preserve_order"],
        ["hours", "seconds"],
        ["hours", "seconds", "preserve_order"],
        ["hours", "seconds", "suffix"],
        ["hours", "seconds", "suffix", "preserve_order"],
        ["hours", "seconds", "zone"],
        ["hours", "seconds", "zone", "preserve_order"],
        ["hours", "suffix"],
        ["hours", "suffix", "preserve_order"],
        ["hours", "suffix", "zone"],
        ["hours", "zone"],
        ["hours", "zone", "preserve_order"],
    ]

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="time", deterministic=deterministic, weight=weight)
        ANY_NOT_QUOTE = pynini.closure(NEMO_NOT_QUOTE, 1)
        NOT_NULLA = pynini.difference(ANY_NOT_QUOTE, "nulla")
        hour = pynutil.delete("hours: \"") + ANY_NOT_QUOTE + delete_double_quote
        hour_ora = hour + pynutil.insert(" óra")
        minute = pynutil.delete("minutes: \"") + NOT_NULLA + delete_double_quote
        minute |= pynutil.delete("minutes: \"nulla\"")
        minute_perc = minute + pynutil.insert(" perc")
        suffix = pynutil.delete("suffix: \"") + ANY_NOT_QUOTE + delete_double_quote
        optional_suffix = pynini.closure(pynini.closure(delete_space) + insert_space + suffix, 0, 1)
        zone = (
            pynutil.delete("zone:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )
        optional_zone = pynini.closure(pynini.closure(delete_space) + insert_space + zone, 0, 1)
        second = pynutil.delete("seconds: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        second |= pynutil.delete("seconds: \"nulla\"")
        second_masodperc = second + pynutil.insert(" masodperc")
        graph = hour_ora + NEMO_SPACE + minute + NEMO_SPACE + suffix + optional_zone
        graph |= delete_field(hour_ora + NEMO_SPACE + minute + NEMO_SPACE + suffix, "preserve_order")
        graph |= delete_field(
            hour_ora + NEMO_SPACE + minute_perc + NEMO_SPACE + second + NEMO_SPACE + suffix, "preserve_order"
        )
        graph |= delete_field(hour_ora + NEMO_SPACE + second + NEMO_SPACE + suffix, "preserve_order")
        graph |= delete_field(
            hour_ora + NEMO_SPACE + minute_perc + NEMO_SPACE + second_masodperc + optional_zone, "preserve_order"
        )
        graph |= delete_field(hour_ora + NEMO_SPACE + second_masodperc + optional_zone, "preserve_order")
        graph |= delete_field(hour + NEMO_SPACE + suffix, "preserve_order")
        graph |= delete_field(hour_ora + optional_zone, "preserve_order")
        graph |= delete_field(hour_ora + NEMO_SPACE + minute_perc + optional_zone, "preserve_order")
        graph |= hour + NEMO_SPACE + minute + NEMO_SPACE + second + optional_suffix + optional_zone
        graph |= hour + NEMO_SPACE + suffix + optional_zone
        graph |= hour + optional_zone
        graph = (
            graph
            @ pynini.cdrewrite(delete_extra_space, "", "", NEMO_SIGMA)
            @ pynini.cdrewrite(pynini.closure(delete_space), "", "[EOS]", NEMO_SIGMA)
        )
        # graph |= graph_hms
        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
