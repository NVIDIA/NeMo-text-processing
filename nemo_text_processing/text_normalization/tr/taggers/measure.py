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

from nemo_text_processing.text_normalization.en.graph_utils import NEMO_CHAR, NEMO_DIGIT, NEMO_SPACE, GraphFst
from nemo_text_processing.text_normalization.tr.graph_utils import attach_suffix
from nemo_text_processing.text_normalization.tr.utils import get_abs_path


class MeasureFst(GraphFst):
    """
    Finite state transducer for classifying measures and percentages, e.g.
        "5 km" -> measure { cardinal { integer: "beş" } units: "kilometre" }
        "5 kg'ye" -> measure { cardinal { integer: "beş" } units: "kilograma" }
        "%18" -> measure { units: "yüzde" cardinal { integer: "on sekiz" } preserve_order: true }
        "%2,5" -> measure { units: "yüzde" decimal { integer_part: "iki buçuk" } preserve_order: true }
        "%14'ü" -> measure { units: "yüzde" cardinal { integer: "on dördü" } preserve_order: true }
        "15%" -> measure { units: "yüzde" cardinal { integer: "on beş" } preserve_order: true }

    Turkish writes the percent sign before the number and reads it first ("yüzde on sekiz"); the English order
    "15%" is read the same way.

    Args:
        cardinal: CardinalFst
        decimal: DecimalFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, cardinal: GraphFst, decimal: GraphFst, deterministic: bool = True):
        super().__init__(name="measure", kind="classify", deterministic=deterministic)

        optional_space = pynini.closure(pynutil.delete(NEMO_SPACE), 0, 1)

        def wrap_cardinal(graph):
            return pynutil.insert("cardinal { integer: \"") + graph + pynutil.insert("\" }")

        def wrap_decimal(graph):
            return pynutil.insert("decimal { ") + graph + pynutil.insert(" }")

        number = wrap_cardinal(cardinal.graph) | wrap_decimal(decimal.final_graph_wo_negative)
        number_with_suffix = wrap_cardinal(cardinal.graph | attach_suffix(cardinal.graph)) | wrap_decimal(
            decimal.final_graph_wo_negative
        )

        percent = pynutil.insert("units: \"yüzde\" ")
        preserve = pynutil.insert(" preserve_order: true")
        percent_first = pynutil.delete("%") + optional_space + percent + number_with_suffix + preserve
        percent_last = percent + number + optional_space + pynutil.delete("%") + preserve

        # "5 km", "2,5 kg", "5 km'ye" -> "beş kilometreye" (the suffix is rebuilt for the full word); "-3 °C"
        units = pynini.string_file(get_abs_path("data/measures/units.tsv"))
        units |= attach_suffix(units)
        minus = pynini.closure(pynutil.insert("negative: ") + pynini.cross("-", "\"true\" "), 0, 1)
        signed = (
            pynutil.insert("cardinal { ")
            + minus
            + pynutil.insert("integer: \"")
            + cardinal.graph
            + pynutil.insert("\" }")
        ) | wrap_decimal(decimal.final_graph)

        def with_units(number_graph, unit_graph):
            return number_graph + optional_space + pynutil.insert(" units: \"") + unit_graph + pynutil.insert("\"")

        # A unit written without a space must have two or more letters and follow a number without a dot ("5km",
        # "2,5kg"): a single letter right after a number is too often part of a name ("802.11g", "5G", "M3").
        space = pynutil.delete(NEMO_SPACE)
        no_dot = pynini.closure(pynini.difference(NEMO_CHAR, "."))
        long_written = pynini.closure(NEMO_CHAR, 2) - pynini.union("m²", "m³", "m2", "m3")
        long_units = pynini.compose(long_written, units)
        unit_graph = signed + space + pynutil.insert(" units: \"") + units + pynutil.insert("\"")
        unit_graph |= pynini.compose(no_dot, signed) + pynutil.insert(" units: \"") + long_units + pynutil.insert("\"")

        # "140/90 mmHg" -> "yüz kırk bölü doksan milimetre cıva"
        plain = ((NEMO_DIGIT - "0") + pynini.closure(NEMO_DIGIT)) @ cardinal.graph
        unit_graph |= with_units(wrap_cardinal(plain + pynini.cross("/", " bölü ") + plain), units)

        # dimensions: "30x20x10 cm" -> "otuz çarpı yirmi çarpı on santimetre"
        times = pynini.closure(pynutil.delete(NEMO_SPACE), 0, 1) + pynini.cross(pynini.union("x", "×"), " çarpı ")
        times += pynini.closure(pynutil.delete(NEMO_SPACE), 0, 1)
        dimensions = cardinal.graph + pynini.closure(times + cardinal.graph, 1, 2)
        unit_graph |= with_units(wrap_cardinal(dimensions), units)

        # speeds read "per hour first": "120 km/sa" -> "saatte yüz yirmi kilometre", "10 m/s" -> "saniyede on metre"
        after_per_word = []  # for "saatte 330 km/sa", where the text already says "saatte"
        for written, per, unit in (("km/sa", "saatte", "kilometre"), ("km/saat", "saatte", "kilometre"),
                                   ("m/s", "saniyede", "metre")):  # fmt: skip
            speed_unit = pynini.cross(written, unit)
            speed_unit |= attach_suffix(speed_unit)
            per_number = wrap_cardinal(pynutil.insert(per + " ") + cardinal.graph)
            unit_graph |= with_units(per_number, speed_unit)
            if per == "saatte":
                after_per_word.append(with_units(wrap_cardinal(cardinal.graph), speed_unit))
        self.fst_speed_after_per_word = self.add_tokens(pynini.union(*after_per_word)).optimize()

        self.graph = (unit_graph | percent_first | percent_last).optimize()
        self.fst = self.add_tokens(self.graph).optimize()
