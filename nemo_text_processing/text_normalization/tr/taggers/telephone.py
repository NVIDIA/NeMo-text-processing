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

from nemo_text_processing.text_normalization.en.graph_utils import NEMO_DIGIT, NEMO_SPACE, GraphFst
from nemo_text_processing.text_normalization.tr.graph_utils import attach_suffix


class TelephoneFst(GraphFst):
    """
    Finite state transducer for classifying Turkish telephone numbers, e.g.
        "0532 123 45 67" -> telephone { number_part: "sıfır beş yüz otuz iki, yüz yirmi üç, kırk beş, altmış yedi" }
        "0850-222-23-35" -> telephone { number_part: "sıfır sekiz yüz elli, iki yüz yirmi iki, yirmi üç, otuz beş" }
        "(0212) 555 44 33" -> telephone { number_part: "sıfır iki yüz on iki, beş yüz elli beş, kırk dört, otuz üç" }
        "+90 532 123 45 67" -> telephone { country_code: "artı doksan" number_part: "beş yüz otuz iki, ..." }
        "444 0 123" -> telephone { number_part: "dört yüz kırk dört, sıfır, yüz yirmi üç" }

    Turkish reads a phone number in its written groups, each group as a number: the area code "0532" as "sıfır beş
    yüz otuz iki", the pairs "45 67" as "kırk beş, altmış yedi". A leading zero inside a group is read ("05" ->
    "sıfır beş"). Commas between the groups give a speech synthesiser the pauses a person makes.

    Args:
        cardinal: CardinalFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, cardinal: GraphFst, deterministic: bool = True):
        super().__init__(name="telephone", kind="classify", deterministic=deterministic)

        zero = pynini.cross("0", "sıfır")
        zero_space = zero + pynutil.insert(NEMO_SPACE)

        def group(n):
            """A group of n digits read as a number, leading zeros one by one: "45" -> "kırk beş", "05" -> "sıfır beş"."""
            readings = ((NEMO_DIGIT - "0") + pynini.closure(NEMO_DIGIT)) @ cardinal.graph  # no leading zero
            readings |= pynini.closure(zero_space, 1) + readings  # leading zeros: "05", "004"
            readings |= pynini.closure(zero_space) + zero  # all zeros: "0", "00"
            # (the closures are bounded by composing with exactly n digits)
            return (NEMO_DIGIT**n @ readings).optimize()

        comma = pynutil.insert("," + NEMO_SPACE)
        sep = pynini.union(NEMO_SPACE, "-", ".")
        delete_sep = pynutil.delete(sep)
        optional_sep = pynini.closure(delete_sep, 0, 1)

        # subscriber number: "123 45 67"
        subscriber = group(3) + optional_sep + comma + group(2) + optional_sep + comma + group(2)
        # operator or area code, read as a number after the trunk zero: "0532" -> "sıfır beş yüz otuz iki"
        operator = ((NEMO_DIGIT - "0") + NEMO_DIGIT**2) @ cardinal.graph
        area = zero + pynutil.insert(NEMO_SPACE) + operator
        area |= pynutil.delete("(") + area + pynutil.delete(")")

        national = area + optional_sep + comma + subscriber
        international = (
            pynutil.insert('country_code: "')
            + pynini.cross("+90", "artı doksan")
            + pynutil.insert('" ')
            + pynutil.delete(pynini.closure(NEMO_SPACE, 0, 1))
            + pynutil.insert('number_part: "')
            + operator
            + optional_sep
            + comma
            + subscriber
            + pynutil.insert('"')
        )
        # call centre numbers: "444 0 123"
        call_centre = group(3) + delete_sep + comma + group(1) + delete_sep + comma + group(3)
        # with an area code: "0212 444 0 123"
        call_centre |= area + delete_sep + comma + call_centre

        # a suffix goes on the last group: "0532 123 45 67'den" -> "... altmış yediden"
        numbers = national | call_centre
        number_part = pynutil.insert('number_part: "') + (numbers | attach_suffix(numbers)) + pynutil.insert('"')
        self.graph = (number_part | international).optimize()
        self.fst = self.add_tokens(self.graph).optimize()
