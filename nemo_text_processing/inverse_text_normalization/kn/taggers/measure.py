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

from nemo_text_processing.inverse_text_normalization.kn.graph_utils import (
    NEMO_CHAR,
    GraphFst,
    convert_space,
    delete_required_space,
    insert_field,
    insert_space,
)
from nemo_text_processing.inverse_text_normalization.kn.utils import get_abs_path


class MeasureFst(GraphFst):
    """
    Finite state transducer for classifying Kannada measures, e.g.
        ಐದು ಕಿಲೋಮೀಟರ್ -> measure { cardinal { integer: "೫" } units: "km" }
        ಎರಡೂವರೆ ಕಿಲೋ -> measure { decimal { integer_part: "೨" fractional_part: "೫" } units: "kg" }
        ಶೇಕಡಾ ಐವತ್ತು -> measure { cardinal { integer: "೫೦" } units: "%" }

    Durations (ನಿಮಿಷ, ದಿನ, ವರ್ಷ ...) are not abbreviated: "೫ ದಿನ" is how they are written.

    Args:
        cardinal: CardinalFst
        decimal: DecimalFst
    """

    def __init__(self, cardinal: GraphFst, decimal: GraphFst):
        super().__init__(name="measure", kind="classify")

        def load(name: str) -> pynini.FstLike:
            return pynini.string_file(get_abs_path(f"data/measure/{name}.tsv"))

        def wrap(name: str, graph: pynini.FstLike) -> pynini.FstLike:
            return pynutil.insert(f"{name} {{ ") + cardinal.optional_minus + graph + pynutil.insert(" }")

        self.value = (
            wrap("cardinal", insert_field("integer", cardinal.graph_no_exception))
            | wrap("decimal", decimal.graph)
            | wrap("decimal", decimal.graph_quarters)
            | wrap("decimal", decimal.graph_without_integer)
        ).optimize()

        units = insert_field("units", convert_space(load("units").invert()))
        percent = pynutil.insert('units: "%"')
        delete_percent = pynutil.delete(load("percent").project("input"))
        delete_percent_prefix = pynutil.delete(load("percent_prefix").project("input"))

        percent_after = pynutil.add_weight(delete_percent, 0.001) + percent
        # ಮಾತ್ರೆ ಪಾಯಿಂಟ್ ಎರಡು ಮಿಲಿಗ್ರಾಂ -> .೨ mg, but in "ಪಿಕಪ್ ಪಾಯಿಂಟ್ ಎರಡು ಕಿಲೋಮೀಟರ್ ದೂರ" it is a place, and in
        # "ಮೆಲ್ಟಿಂಗ್ ಪಾಯಿಂಟ್ ಐವತ್ತು ಡಿಗ್ರಿ" a temperature
        symbols = pynini.project(load("units"), "input")
        small = pynini.difference(symbols, pynini.union("km", "m", "mi", "ft", "°" + pynini.closure(NEMO_CHAR)))
        small_units = insert_field("units", convert_space(load("units").invert() @ small))
        after_point = wrap("decimal", decimal.graph_after_point)

        self.graph = pynini.union(
            self.value + delete_required_space + insert_space + (units | percent_after),
            after_point + delete_required_space + insert_space + (small_units | percent_after),
            delete_percent_prefix + delete_required_space + (self.value | after_point) + insert_space + percent,
        ).optimize()
        self.fst = self.add_tokens(self.graph).optimize()
