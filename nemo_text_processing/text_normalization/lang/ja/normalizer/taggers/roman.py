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

from nemo_text_processing.text_normalization.base import Roman
from nemo_text_processing.text_normalization.base.graph_utils import TokenFst, get_abs_path, insert_space, load_labels


class RomanFst(Roman):
    """
    Finite state transducer for classifying Roman numerals in supported contexts.

    Examples:
        第III章 -> tokens { name: "第三章" }
        Chapter IV -> tokens { name: "Chapter 四" }
        Century XXI -> tokens { name: "Century 二十一" }
    """

    layout = [["name"]]

    def __init__(self, cardinal: TokenFst, deterministic: bool = True, weight: float = 0):
        super().__init__(name="roman", deterministic=deterministic, weight=weight)

        roman_values = {
            roman: int(value)
            for roman, value in load_labels(
                get_abs_path(
                    "nemo_text_processing.text_normalization.lang.ja.normalizer", "data/roman/roman_numerals.tsv"
                )
            )
        }
        valid_roman_pairs = []
        for number in range(1, 4000):
            roman = self._int_to_roman(number, roman_values)
            valid_roman_pairs.append((roman, str(number)))
            valid_roman_pairs.append((roman.lower(), str(number)))

        roman_to_number = pynini.string_map(valid_roman_pairs).optimize()
        roman_to_cardinal = roman_to_number @ cardinal.just_cardinals

        japanese_prefix = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.ja.normalizer", "data/roman/japanese_prefix.tsv"
            )
        )
        japanese_suffix = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.ja.normalizer", "data/roman/japanese_suffix.tsv"
            )
        )
        japanese_context = japanese_prefix + roman_to_cardinal + japanese_suffix

        key_cardinal = pynini.union(
            *[
                pynini.accep(x[0])
                for x in load_labels(
                    get_abs_path(
                        "nemo_text_processing.text_normalization.lang.ja.normalizer", "data/roman/key_cardinal.tsv"
                    )
                )
            ]
        )
        cardinal_context = key_cardinal + pynutil.delete(" ") + insert_space + roman_to_cardinal

        graph = japanese_context | cardinal_context
        self.fst = (pynutil.insert('name: "') + graph.optimize() + pynutil.insert('"')).optimize()

    @staticmethod
    def _int_to_roman(number: int, roman_values: dict) -> str:
        value_to_roman = sorted(((value, roman) for roman, value in roman_values.items()), reverse=True)
        result = []
        remaining = number
        for value, roman in value_to_roman:
            while remaining >= value:
                result.append(roman)
                remaining -= value
        return "".join(result)
