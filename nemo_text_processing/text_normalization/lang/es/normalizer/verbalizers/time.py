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
    NEMO_NOT_QUOTE,
    NEMO_SIGMA,
    TokenFst,
    delete_double_quote,
    delete_field,
    delete_space,
    get_abs_path,
    insert_space,
)
from nemo_text_processing.text_normalization.base import Time

alt_minutes = pynini.string_file(
    get_abs_path("nemo_text_processing.text_normalization.lang.es.normalizer", "data/time/alt_minutes.tsv")
)

morning_times = pynini.string_file(
    get_abs_path("nemo_text_processing.text_normalization.lang.es.normalizer", "data/time/morning_times.tsv")
)
afternoon_times = pynini.string_file(
    get_abs_path("nemo_text_processing.text_normalization.lang.es.normalizer", "data/time/afternoon_times.tsv")
)
evening_times = pynini.string_file(
    get_abs_path("nemo_text_processing.text_normalization.lang.es.normalizer", "data/time/evening_times.tsv")
)


class TimeFst(Time):
    """
    Finite state transducer for verbalizing time, e.g.
        time { hours: "doce" minutes: "media" suffix: "a m" } -> doce y media de la noche
        time { hours: "doce" } -> twelve o'clock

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
        ["hours", "minutes", "seconds", "zone"],
        ["hours", "minutes", "seconds", "zone", "preserve_order"],
        ["hours", "minutes", "suffix"],
        ["hours", "minutes", "suffix", "preserve_order"],
        ["hours", "minutes", "suffix", "zone"],
        ["hours", "minutes", "suffix", "zone", "preserve_order"],
        ["hours", "minutes", "zone"],
        ["hours", "minutes", "zone", "preserve_order"],
        ["hours", "preserve_order"],
        ["hours", "suffix"],
        ["hours", "suffix", "preserve_order"],
        ["hours", "suffix", "zone"],
        ["hours", "suffix", "zone", "preserve_order"],
        ["hours", "zone"],
        ["hours", "zone", "preserve_order"],
    ]

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="time", deterministic=deterministic, weight=weight)

        change_minutes = pynini.cdrewrite(alt_minutes, pynini.accep("[BOS]"), pynini.accep("[EOS]"), NEMO_SIGMA)

        morning_phrases = pynini.cross("am", "de la mañana")
        afternoon_phrases = pynini.cross("pm", "de la tarde")
        evening_phrases = pynini.cross("pm", "de la noche")

        # For the 12's
        mid_times = pynini.accep("doce")
        mid_phrases = (
            pynini.string_map([("pm", "del mediodía"), ("am", "de la noche")])
            if deterministic
            else pynini.string_map(
                [
                    ("pm", "de la mañana"),
                    ("pm", "del día"),
                    ("pm", "del mediodía"),
                    ("am", "de la noche"),
                    ("am", "de la medianoche"),
                ]
            )
        )

        hour = (
            pynutil.delete("hours:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )
        minute = (
            pynutil.delete("minutes:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )
        minute = (minute @ change_minutes) if deterministic else pynini.union(minute, minute @ change_minutes)

        suffix = (
            pynutil.delete("suffix:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )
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

        graph_hms = (
            hour
            + pynutil.insert(" horas ")
            + pynini.closure(delete_space)
            + minute
            + pynutil.insert(" minutos y ")
            + pynini.closure(delete_space)
            + second
            + pynutil.insert(" segundos")
        )

        graph_hm = hour + pynini.closure(delete_space) + pynutil.insert(" y ") + minute
        graph_hm |= pynini.union(
            (hour @ morning_times)
            + pynini.closure(delete_space)
            + pynutil.insert(" y ")
            + minute
            + pynini.closure(delete_space)
            + insert_space
            + (suffix @ morning_phrases),
            (hour @ afternoon_times)
            + pynini.closure(delete_space)
            + pynutil.insert(" y ")
            + minute
            + pynini.closure(delete_space)
            + insert_space
            + (suffix @ afternoon_phrases),
            (hour @ evening_times)
            + pynini.closure(delete_space)
            + pynutil.insert(" y ")
            + minute
            + pynini.closure(delete_space)
            + insert_space
            + (suffix @ evening_phrases),
            (hour @ mid_times)
            + pynini.closure(delete_space)
            + pynutil.insert(" y ")
            + minute
            + pynini.closure(delete_space)
            + insert_space
            + (suffix @ mid_phrases),
        )

        graph_h = pynini.union(
            hour,
            (hour @ morning_times) + pynini.closure(delete_space) + insert_space + (suffix @ morning_phrases),
            (hour @ afternoon_times) + pynini.closure(delete_space) + insert_space + (suffix @ afternoon_phrases),
            (hour @ evening_times) + pynini.closure(delete_space) + insert_space + (suffix @ evening_phrases),
            (hour @ mid_times) + pynini.closure(delete_space) + insert_space + (suffix @ mid_phrases),
        )

        graph = (graph_hms | graph_hm | graph_h) + optional_zone

        if not deterministic:
            graph_style_1 = pynutil.delete(" style: \"1\"")
            graph_style_2 = pynutil.delete(" style: \"2\"")

            graph_menos = hour + pynini.closure(delete_space) + pynutil.insert(" menos ") + minute + graph_style_1
            graph_menos |= (
                (hour @ morning_times)
                + pynini.closure(delete_space)
                + pynutil.insert(" menos ")
                + minute
                + pynini.closure(delete_space)
                + insert_space
                + (suffix @ morning_phrases)
                + graph_style_1
            )
            graph_menos |= (
                (hour @ afternoon_times)
                + pynini.closure(delete_space)
                + pynutil.insert(" menos ")
                + minute
                + pynini.closure(delete_space)
                + insert_space
                + (suffix @ afternoon_phrases)
                + graph_style_1
            )
            graph_menos |= (
                (hour @ evening_times)
                + pynini.closure(delete_space)
                + pynutil.insert(" menos ")
                + minute
                + pynini.closure(delete_space)
                + insert_space
                + (suffix @ evening_phrases)
                + graph_style_1
            )
            graph_menos |= (
                (hour @ mid_times)
                + pynini.closure(delete_space)
                + pynutil.insert(" menos ")
                + minute
                + pynini.closure(delete_space)
                + insert_space
                + (suffix @ mid_phrases)
                + graph_style_1
            )
            graph_menos += optional_zone

            graph_para = minute + pynutil.insert(" para las ") + pynini.closure(delete_space) + hour + graph_style_2
            graph_para |= (
                minute
                + pynutil.insert(" para las ")
                + pynini.closure(delete_space)
                + (hour @ morning_times)
                + pynini.closure(delete_space)
                + insert_space
                + (suffix @ morning_phrases)
                + graph_style_2
            )
            graph_para |= (
                minute
                + pynutil.insert(" para las ")
                + pynini.closure(delete_space)
                + (hour @ afternoon_times)
                + pynini.closure(delete_space)
                + insert_space
                + (suffix @ afternoon_phrases)
                + graph_style_2
            )
            graph_para |= (
                minute
                + pynutil.insert(" para las ")
                + pynini.closure(delete_space)
                + (hour @ evening_times)
                + pynini.closure(delete_space)
                + insert_space
                + (suffix @ evening_phrases)
                + graph_style_2
            )
            graph_para |= (
                minute
                + pynutil.insert(" para las ")
                + pynini.closure(delete_space)
                + (hour @ mid_times)
                + pynini.closure(delete_space)
                + insert_space
                + (suffix @ mid_phrases)
                + graph_style_2
            )
            graph_para += optional_zone
            graph_para @= pynini.cdrewrite(
                pynini.cross(" las ", " la "), "para", "una", NEMO_SIGMA
            )  # Need agreement with one

            graph |= graph_menos | graph_para
        delete_tokens = self.delete_tokens(delete_field(graph, "preserve_order"))
        self.fst = delete_tokens.optimize()
