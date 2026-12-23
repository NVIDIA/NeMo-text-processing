# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# Copyright (c) 2026, Doruk Dumlu.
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

from nemo_text_processing.text_normalization.en.graph_utils import NEMO_CHAR, NEMO_SPACE, GraphFst
from nemo_text_processing.text_normalization.tr.graph_utils import attach_suffix
from nemo_text_processing.text_normalization.tr.utils import get_abs_path

# Speeds are read "per hour" first: "120 km/sa" -> "saatte yüz yirmi kilometre"
SPEEDS = [("km/sa", "saatte", "kilometre"), ("km/saat", "saatte", "kilometre"), ("m/s", "saniyede", "metre")]


class MeasureFst(GraphFst):
    """
    Finite state transducer for classifying measures and percentages, e.g.
        "5 km" -> measure { cardinal { integer: "beş" } units: "kilometre" }
        "-3 °C" -> measure { cardinal { negative: "true" integer: "üç" } units: "santigrat derece" }
        "5 kg'ye" -> measure { cardinal { integer: "beş" } units: "kilograma" }
        "140/90 mmHg" -> measure { fraction { numerator: "yüz kırk" denominator: "doksan"
            morphosyntactic_features: "bölü" } units: "milimetre cıva" }
        "120 km/sa" -> measure { morphosyntactic_features: "saatte" cardinal { integer: "yüz yirmi" }
            units: "kilometre" preserve_order: true }
        "%18" -> measure { units: "yüzde" cardinal { integer: "on sekiz" } preserve_order: true }
        "%14'ü" -> measure { units: "yüzde" cardinal { integer: "on dördü" } preserve_order: true }

    Turkish writes the percent sign before the number and reads it first ("yüzde on sekiz"); the English order
    "15%" is read the same way. A suffix after a unit is rebuilt for the full word ("km'ye" -> "kilometreye").

    Args:
        cardinal: CardinalFst
        decimal: DecimalFst
        fraction: FractionFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, cardinal: GraphFst, decimal: GraphFst, fraction: GraphFst, deterministic: bool = True):
        super().__init__(name="measure", kind="classify", deterministic=deterministic)

        optional_space = pynini.closure(pynutil.delete(NEMO_SPACE), 0, 1)
        space = pynutil.delete(NEMO_SPACE)
        preserve = pynutil.insert(" preserve_order: true")

        def wrap(name, graph):
            return pynutil.insert(name + " { ") + graph + pynutil.insert(" }")

        def units_field(graph):
            return pynutil.insert(' units: "') + graph + pynutil.insert('"')

        integer = pynutil.insert('integer: "') + cardinal.graph + pynutil.insert('"')
        minus = pynini.closure(pynutil.insert("negative: ") + pynini.cross("-", '"true" '), 0, 1)
        number = wrap("cardinal", integer) | wrap("decimal", decimal.final_graph_wo_negative)
        signed = wrap("cardinal", minus + integer) | wrap("decimal", decimal.final_graph)

        # percent
        percent_number = number | wrap(
            "cardinal", pynutil.insert('integer: "') + attach_suffix(cardinal.graph) + pynutil.insert('"')
        )
        percent = pynutil.insert('units: "yüzde" ')
        percent_first = pynutil.delete("%") + optional_space + percent + percent_number + preserve
        percent_last = percent + number + optional_space + pynutil.delete("%") + preserve

        # units: "5 km", "2,5 kg", "5 km'ye"
        units = pynini.string_file(get_abs_path("data/measures/units.tsv"))
        units |= attach_suffix(units)
        self.units = units.optimize()  # written unit -> spoken unit, also used by RangeFst
        unit_graph = signed + space + units_field(units)
        # Without a space only units of two or more letters after a number without a dot ("5km", "2,5kg"): a single
        # letter right after a number is too often part of a name ("802.11g", "5G").
        long_units = pynini.compose(pynini.closure(NEMO_CHAR, 2) - pynini.union("m2", "m3"), units)
        no_dot = pynini.closure(pynini.difference(NEMO_CHAR, "."))
        unit_graph |= pynini.compose(no_dot, signed) + units_field(long_units)
        # "140/90 mmHg"
        unit_graph |= wrap("fraction", fraction.division) + space + units_field(units)

        # speeds: the "per" word is read first, so it is a feature emitted before the number
        speed_graphs, self.speeds_after_per_word = [], []
        for written, per, unit in SPEEDS:
            speed_unit = pynini.cross(written, unit)
            speed_unit = units_field(speed_unit | attach_suffix(speed_unit))
            speed_graphs.append(
                pynutil.insert(f'morphosyntactic_features: "{per}" ') + number + optional_space + speed_unit + preserve
            )
            if per == "saatte":  # "saatte 330 km/sa", where the text already says "saatte" (see ContextFst)
                self.speeds_after_per_word.append(number + optional_space + speed_unit)
        self.speeds_after_per_word = self.add_tokens(pynini.union(*self.speeds_after_per_word)).optimize()

        self.graph = (unit_graph | pynini.union(*speed_graphs) | percent_first | percent_last).optimize()
        self.fst = self.add_tokens(self.graph).optimize()
