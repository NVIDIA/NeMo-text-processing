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
    NEMO_NOT_QUOTE,
    TokenFst,
    delete_double_quote,
    delete_field,
    delete_space,
    insert_space,
)


class TimeFst(Time):
    """
    Finite state transducer for verbalizing Portuguese time, e.g.
        time { hours: "catorze" minutes: "trinta" preserve_order: true } -> catorze horas e trinta
        time { hours: "um" minutes: "trinta" preserve_order: true } -> uma hora e trinta
        time { hours: "dois" minutes: "quinze" preserve_order: true } -> duas horas e quinze
        time { hours: "onze" suffix: "da manhã" preserve_order: true } -> onze horas da manhã
        time { hours: "vinte e um" minutes: "dezoito" suffix: "da tarde" preserve_order: true }
            -> vinte e uma horas e dezoito da tarde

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
        ["hours", "minutes", "suffix"],
        ["hours", "minutes", "suffix", "preserve_order"],
        ["hours", "preserve_order"],
        ["hours", "suffix"],
        ["hours", "suffix", "preserve_order"],
    ]

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="time", deterministic=deterministic, weight=weight)

        quoted = pynini.closure(NEMO_NOT_QUOTE, 1)

        minutes_val = pynutil.delete('minutes: "') + quoted + delete_double_quote
        seconds_val = pynutil.delete('seconds: "') + quoted + delete_double_quote
        suffix_val = pynutil.delete('suffix: "') + quoted + delete_double_quote

        gap = pynini.closure(delete_space) + insert_space
        suffix_out = pynini.closure(gap + suffix_val, 0, 1)

        hours_default = pynutil.delete('hours: "') + quoted + delete_double_quote + gap + pynutil.insert("horas")
        # Match whitespace after the closing quote (same as hours_default's gap) so the path composes
        # with minutes/suffix fields; otherwise only the generic "… horas" branch accepts the token.
        hours_um = (
            pynutil.delete('hours: "')
            + pynutil.delete("um")
            + delete_double_quote
            + pynini.closure(delete_space)
            + pynutil.insert("uma hora")
        )
        hours_dois = (
            pynutil.delete('hours: "')
            + pynutil.delete("dois")
            + delete_double_quote
            + pynini.closure(delete_space)
            + pynutil.insert("duas horas")
        )
        hours_vinte_um = (
            pynutil.delete('hours: "')
            + pynutil.delete("vinte e um")
            + delete_double_quote
            + pynini.closure(delete_space)
            + pynutil.insert("vinte e uma horas")
        )
        hours_vinte_dois = (
            pynutil.delete('hours: "')
            + pynutil.delete("vinte e dois")
            + delete_double_quote
            + pynini.closure(delete_space)
            + pynutil.insert("vinte e duas horas")
        )
        # Prefer feminine hour phrases over the generic ``… horas`` path (tie-break by weight).
        hour_phrase = (
            pynutil.add_weight(hours_um, -0.01)
            | pynutil.add_weight(hours_dois, -0.01)
            | pynutil.add_weight(hours_vinte_um, -0.01)
            | pynutil.add_weight(hours_vinte_dois, -0.01)
            | hours_default
        ).optimize()

        graph_hms = delete_field(
            hour_phrase
            + insert_space
            + pynutil.insert("e")
            + insert_space
            + minutes_val
            + gap
            + pynutil.insert("minutos")
            + insert_space
            + pynutil.insert("e")
            + insert_space
            + seconds_val
            + gap
            + pynutil.insert("segundos")
            + suffix_out,
            "preserve_order",
        )

        with_minutes = delete_field(
            hour_phrase + insert_space + pynutil.insert("e") + insert_space + minutes_val + suffix_out,
            "preserve_order",
        )

        hours_only = delete_field(hour_phrase + suffix_out, "preserve_order")

        graph = pynini.union(graph_hms, with_minutes, hours_only).optimize()
        self.fst = self.delete_tokens(graph).optimize()
