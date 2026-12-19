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
    NEMO_SIGMA,
    NEMO_SPACE,
    TokenFst,
    delete_double_quote,
    delete_extra_space,
    delete_space,
    insert_space,
)
from nemo_text_processing.text_normalization.base import Time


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
        ["hours", "minutes", "seconds"],
        ["hours", "minutes", "seconds", "suffix"],
        ["hours", "minutes", "seconds", "suffix", "zone"],
        ["hours", "minutes", "seconds", "zone"],
        ["hours", "minutes", "suffix"],
        ["hours", "minutes", "suffix", "zone"],
        ["hours", "minutes", "zone"],
        ["hours", "suffix"],
        ["hours", "suffix", "zone"],
        ["hours", "zone"],
    ]

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="time", deterministic=deterministic, weight=weight)
        ANY_NOT_QUOTE = pynini.closure(NEMO_NOT_QUOTE, 1)
        NOT_NOLL = pynini.difference(ANY_NOT_QUOTE, "noll")
        hour = (
            pynutil.delete("hours:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + ANY_NOT_QUOTE
            + delete_double_quote
        )
        minute = (
            pynutil.delete("minutes:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + NOT_NOLL
            + delete_double_quote
        )
        minute |= (
            pynutil.delete("minutes:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynutil.delete("noll")
            + delete_double_quote
        )
        if not deterministic:
            minute |= (
                pynutil.delete("minutes:")
                + pynini.closure(delete_space)
                + delete_double_quote
                + pynini.cross("noll", "noll noll")
                + delete_double_quote
            )
        suffix = (
            pynutil.delete("suffix:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + ANY_NOT_QUOTE
            + delete_double_quote
        )
        optional_suffix = pynini.closure(pynini.closure(delete_space) + insert_space + suffix, 0, 1)
        zone = (
            pynutil.delete("zone:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )
        optional_zone = pynini.closure(pynini.closure(delete_space) + insert_space + zone, 0, 1)
        second = (
            pynutil.delete("seconds:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )
        # graph_hms = (
        #     hour
        #     + pynutil.insert(" hours ")
        #     + delete_space
        #     + minute
        #     + pynutil.insert(" minutes and ")
        #     + delete_space
        #     + second
        #     + pynutil.insert(" seconds")
        #     + optional_suffix
        #     + optional_zone
        # )
        # graph_hms @= pynini.cdrewrite(
        #     pynutil.delete("o ")
        #     | pynini.cross("one minutes", "one minute")
        #     | pynini.cross("one seconds", "one second")
        #     | pynini.cross("one hours", "one hour"),
        #     pynini.union(" ", "[BOS]"),
        #     "",
        #     NEMO_SIGMA,
        # )
        graph = hour + NEMO_SPACE + minute + optional_suffix + optional_zone
        graph |= hour + NEMO_SPACE + minute + NEMO_SPACE + second + optional_suffix + optional_zone
        graph |= hour + NEMO_SPACE + suffix + optional_zone
        graph |= hour + optional_zone
        graph = (
            graph
            @ pynini.cdrewrite(delete_extra_space, "", "", NEMO_SIGMA)
            @ pynini.cdrewrite(pynini.closure(delete_space), "", "[EOS]", NEMO_SIGMA)
        )
        # graph |= graph_hms
        self.graph = graph
        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
