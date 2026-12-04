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

from nemo_text_processing.text_normalization.en.graph_utils import NEMO_SIGMA, NEMO_SPACE, GraphFst
from nemo_text_processing.text_normalization.tr.graph_utils import APOSTROPHE
from nemo_text_processing.text_normalization.tr.utils import get_abs_path

# Written ordinal endings after the digits: "5'inci", "3üncü", "2'nci"
WRITTEN_ENDINGS = pynini.union("inci", "ıncı", "uncu", "üncü", "nci", "ncı", "ncu", "ncü")


def to_roman(number: int) -> str:
    """1 -> "I", 14 -> "XIV", 100 -> "C"."""
    out = ""
    for value, letters in ((100, "C"), (90, "XC"), (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV")):
        while number >= value:
            out += letters
            number -= value
    return out + "I" * number


class OrdinalFst(GraphFst):
    """
    Finite state transducer for classifying ordinals, e.g.
        "5'inci" -> ordinal { integer: "beşinci" }
        "3üncü" -> ordinal { integer: "üçüncü" }
        "21." -> ordinal { integer: "yirmi birinci" } (only through self.fst_dot, see below)

    The ordinal suffix follows vowel harmony with the last number word, so the last word is replaced from a table
    ("bir" -> "birinci", "üç" -> "üçüncü", "altı" -> "altıncı").

    A number followed by a dot is an ordinal only before a word ("5. sırada" -> "beşinci sırada"); at the end of a
    sentence it is a number and a full stop. self.fst_dot is therefore kept apart and used by ContextFst only in
    front of a lower-case word or a known noun.

    Args:
        cardinal: CardinalFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, cardinal: GraphFst, deterministic: bool = True):
        super().__init__(name="ordinal", kind="classify", deterministic=deterministic)

        endings = pynini.string_file(get_abs_path("data/ordinals/ordinal_endings.tsv"))
        last_word_to_ordinal = pynini.union(endings, NEMO_SIGMA + NEMO_SPACE + endings)
        self.graph = (cardinal.graph @ last_word_to_ordinal).optimize()

        written = self.graph + pynini.closure(pynutil.delete(APOSTROPHE), 0, 1) + pynutil.delete(WRITTEN_ENDINGS)
        dotted = self.graph + pynutil.delete(".")

        self.fst = self.add_tokens(pynutil.insert('integer: "') + written + pynutil.insert('"')).optimize()
        self.fst_dot = self.add_tokens(pynutil.insert('integer: "') + dotted + pynutil.insert('"')).optimize()

        # Roman numerals with a dot are ordinals: "XX. yüzyıl", "II. Mehmet", "XVI. Louis". Single letters other
        # than I, V and X are left alone, so that initials ("Lyndon B. Johnson", "C. Fernandez") stay names.
        romans = [(to_roman(n), str(n)) for n in range(1, 101)]
        romans = [(r, n) for r, n in romans if len(r) > 1 or r in ("I", "V", "X")]
        roman = (pynini.string_map(romans) @ self.graph) + pynutil.delete(".")
        self.fst_roman_dot = self.add_tokens(pynutil.insert('integer: "') + roman + pynutil.insert('"')).optimize()
