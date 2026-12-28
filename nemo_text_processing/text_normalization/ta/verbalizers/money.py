# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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

from nemo_text_processing.text_normalization.ta.graph_utils import NEMO_NOT_QUOTE, NEMO_SPACE, POINT, GraphFst


class MoneyFst(GraphFst):
    """
    Finite state transducer for verbalizing money, e.g.
        money { integer_part: "பன்னிரண்டு" currency_maj: "ரூபாய்" } -> பன்னிரண்டு ரூபாய்
        money { integer_part: "பன்னிரண்டு" currency_maj: "ரூபாய்" fractional_part: "ஐம்பது" currency_min: "பைசா" } -> பன்னிரண்டு ரூபாய் ஐம்பது பைசா
        money { fractional_part: "ஐம்பது" currency_min: "பைசா" } -> ஐம்பது பைசா
        money { integer_part: "ஒன்று" fractional_part: "இரண்டு இரண்டு மூன்று" currency_maj: "ரூபாய்" } -> ஒன்று புள்ளி இரண்டு இரண்டு மூன்று ரூபாய்
        money { fractional_part: "இரண்டு இரண்டு மூன்று" currency_maj: "ரூபாய்" } -> புள்ளி இரண்டு இரண்டு மூன்று ரூபாய்

    Args:
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, deterministic: bool = True):
        super().__init__(name="money", kind="verbalize", deterministic=deterministic)

        value = pynini.closure(NEMO_NOT_QUOTE, 1) + pynutil.delete('"')
        space = pynini.accep(NEMO_SPACE)

        integer = pynutil.delete('integer_part: "') + value
        major_name = pynutil.delete('currency_maj: "') + value
        fraction = pynutil.delete('fractional_part: "') + value
        minor_name = pynutil.delete('currency_min: "') + value

        major = integer + space + major_name
        minor = fraction + space + minor_name
        point_fraction = pynutil.insert(f"{POINT} ") + fraction + space + major_name
        decimal = integer + space + point_fraction

        graph = major | (major + space + minor) | minor | decimal | point_fraction
        self.fst = self.delete_tokens(graph).optimize()
