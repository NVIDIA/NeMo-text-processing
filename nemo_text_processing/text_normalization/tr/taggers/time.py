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

from nemo_text_processing.text_normalization.en.graph_utils import NEMO_DIGIT, GraphFst
from nemo_text_processing.text_normalization.tr.graph_utils import attach_suffix


class TimeFst(GraphFst):
    """
    Finite state transducer for classifying time, e.g.
        "14:30" -> time { hours: "on dört" minutes: "otuz" }
        "09:05" -> time { hours: "dokuz" minutes: "sıfır beş" }
        "10:00" -> time { hours: "on" }
        "14:30'da" -> time { hours: "on dört" minutes: "otuzda" }
        "10:00'a" -> time { hours: "ona" }
        "14.30'da" -> time { hours: "on dört" minutes: "otuzda" }
        "09.30" -> time { hours: "dokuz" minutes: "otuz" }

    Full hours drop the minutes ("saat on"). A suffix goes on the last word read. With a dot, "14.30" is a time
    only when a suffix follows or the hour has a leading zero; otherwise it is left to the decimal grammar.

    Args:
        cardinal: CardinalFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, cardinal: GraphFst, deterministic: bool = True):
        super().__init__(name="time", kind="classify", deterministic=deterministic)

        hour_values = pynini.union(*[str(h) for h in range(0, 25)])
        hours_padded = pynini.union(*[f"0{h}" for h in range(0, 10)])
        to_words = pynini.closure(pynutil.delete("0"), 0, 1) + cardinal.graph
        hours = ((hour_values | hours_padded) @ to_words).optimize()
        hours_leading_zero = (hours_padded @ to_words).optimize()
        zero_hour = pynini.union("0", "00")

        # "01".."59": "05" -> "sıfır beş", "30" -> "otuz"; "00" is handled by the callers
        minutes = pynini.union(
            pynini.cross("0", "sıfır ") + ((NEMO_DIGIT - "0") @ cardinal.graph),
            (pynini.union("1", "2", "3", "4", "5") + NEMO_DIGIT) @ cardinal.graph,
        ).optimize()

        def field(name, graph, first=False):
            return pynutil.insert(("" if first else " ") + f'{name}: "') + graph + pynutil.insert('"')

        def build(hour_graph, sep, with_suffix):
            suffix = attach_suffix if with_suffix else (lambda g: g)
            no_seconds = pynini.closure(pynutil.delete(sep + "00"), 0, 1) if sep == ":" else pynini.accep("")
            with_minutes = (
                field("hours", hour_graph, first=True)
                + pynutil.delete(sep)
                + field("minutes", suffix(minutes + no_seconds))
            )
            # "10:00" -> "on", "24:00'te" -> "yirmi dörtte"; midnight is "sıfır sıfır"
            full = pynini.difference(pynini.project(hour_graph, "input"), zero_hour) @ hour_graph
            midnight = pynini.cross(zero_hour, "sıfır sıfır")
            full_hour = field("hours", suffix((full | midnight) + pynutil.delete(sep + "00") + no_seconds), first=True)
            graphs = [with_minutes, full_hour]
            if sep == ":":
                with_seconds = (
                    field("hours", hour_graph, first=True)
                    + pynutil.delete(sep)
                    + field("minutes", minutes | pynini.cross("00", "sıfır"))
                    + pynutil.delete(sep)
                    + field("seconds", suffix(minutes))
                )
                graphs.append(with_seconds)
            return pynini.union(*graphs)

        colon = build(hours, ":", False) | build(hours, ":", True)
        dot = build(hours, ".", True) | build(hours_leading_zero, ".", False)
        # a full hour with a dot ("akşam 19.00") is a time; a decimal is not written with ".00"
        dot |= pynini.compose(pynini.closure(NEMO_DIGIT, 1, 2) + ".00", build(hours, ".", False))

        # without a suffix or a leading zero, "17.30" is a time only in context ("saat 17.30", "09.00-17.30");
        # tokenize_and_classify uses these
        self.colon = build(hours, ":", False).optimize()
        self.dot_in_context = build(hours, ".", False).optimize()

        self.graph = (colon | dot).optimize()
        self.fst = self.add_tokens(self.graph).optimize()
