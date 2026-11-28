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

from nemo_text_processing.text_normalization.en.graph_utils import NEMO_SPACE, GraphFst
from nemo_text_processing.text_normalization.tr.graph_utils import APOSTROPHE, SUFFIX, attach_suffix
from nemo_text_processing.text_normalization.tr.utils import get_abs_path


class MeasureFst(GraphFst):
    """
    Finite state transducer for classifying measures, e.g.
        "5 km" -> measure { cardinal { integer: "beş" } units: "kilometre" }
        "2,5 kg" -> measure { decimal { integer_part: "iki" fractional_part: "beş" } units: "kilogram" }
        "5 km'ye" -> measure { cardinal { integer: "beş" } units: "kilometreye" }
        "%18" -> measure { units: "yüzde" cardinal { integer: "on sekiz" } preserve_order: true }
        "%14'ü" -> measure { units: "yüzde" cardinal { integer: "on dördü" } preserve_order: true }

    Turkish writes the percent sign before the number and reads it first ("yüzde on sekiz"); the English order
    "15%" is read the same way. A suffix after a unit abbreviation follows the full word ("km'ye" -> "kilometreye").

    Args:
        cardinal: CardinalFst
        decimal: DecimalFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, cardinal: GraphFst, decimal: GraphFst, deterministic: bool = True):
        super().__init__(name="measure", kind="classify", deterministic=deterministic)

        units = pynini.string_file(get_abs_path("data/measures/units.tsv"))
        units |= units + pynutil.delete(APOSTROPHE) + SUFFIX
        optional_space = pynini.closure(pynutil.delete(NEMO_SPACE), 0, 1)

        def wrap_cardinal(graph):
            return pynutil.insert('cardinal { integer: "') + graph + pynutil.insert('" }')

        def wrap_decimal(graph):
            return pynutil.insert("decimal { ") + graph + pynutil.insert(" }")

        number = wrap_cardinal(cardinal.graph) | wrap_decimal(decimal.final_graph_wo_negative)
        number_with_suffix = wrap_cardinal(cardinal.graph | attach_suffix(cardinal.graph)) | wrap_decimal(
            decimal.final_graph_wo_negative
        )

        unit_graph = number + optional_space + pynutil.insert(' units: "') + units + pynutil.insert('"')

        percent = pynutil.insert('units: "yüzde" ')
        preserve = pynutil.insert(" preserve_order: true")
        percent_first = pynutil.delete("%") + optional_space + percent + number_with_suffix + preserve
        percent_last = percent + number + optional_space + pynutil.delete("%") + preserve

        self.graph = (unit_graph | percent_first | percent_last).optimize()
        self.fst = self.add_tokens(self.graph).optimize()
