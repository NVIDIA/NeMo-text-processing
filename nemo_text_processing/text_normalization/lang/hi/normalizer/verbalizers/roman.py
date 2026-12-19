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

from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_NOT_QUOTE,
    TokenFst,
    delete_double_quote,
    delete_zero_or_one_space,
    get_abs_path,
    insert_space,
)
from nemo_text_processing.text_normalization.base import Roman


class RomanFst(Roman):
    """
    Finite state transducer for verbalizing Roman numerals in Hindi.
        roman { preserve_order: true key_cardinal: "भास्कर" integer: "II" } -> भास्कर दो
        roman { preserve_order: true key_cardinal: "कक्षा" integer: "XII" } -> कक्षा बारह
        roman { preserve_order: true integer: "XII" default_ordinal: "बारहवीं" key_cardinal: "कक्षा" } -> बारहवीं कक्षा
        roman { preserve_order: true integer: "IV" default_ordinal: "चौथी" key_cardinal: "कक्षा" } -> चौथी कक्षा

    Args:
        deterministic: if True will provide a single transduction option,
            for False multiple options (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["integer", "default_ordinal"],
        ["integer", "default_ordinal", "key_cardinal"],
        ["integer", "default_ordinal", "key_cardinal", "preserve_order"],
        ["integer", "default_ordinal", "preserve_order"],
        ["integer", "key_cardinal"],
        ["integer", "key_cardinal", "preserve_order"],
        ["key_cardinal", "integer"],
        ["key_cardinal", "integer", "preserve_order"],
        ["preserve_order", "integer", "default_ordinal"],
        ["preserve_order", "integer", "default_ordinal", "key_cardinal"],
        ["preserve_order", "integer", "key_cardinal"],
        ["preserve_order", "key_cardinal", "integer"],
    ]

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="roman", deterministic=deterministic, weight=weight)

        roman_to_spoken = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.hi.normalizer", "data/roman/roman_to_spoken.tsv"
            )
        ).optimize()

        key_cardinal = (
            pynutil.delete('key_cardinal: "') + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        ).optimize()

        integer = (pynutil.delete('integer: "') + roman_to_spoken + delete_double_quote).optimize()

        default_ordinal = (
            pynutil.delete('default_ordinal: "') + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        ).optimize()

        ignore_integer = (
            pynutil.delete('integer: "') + pynutil.delete(pynini.closure(NEMO_NOT_QUOTE, 1)) + delete_double_quote
        ).optimize()

        drop_preserve_order = pynini.closure(
            delete_zero_or_one_space
            + pynutil.delete("preserve_order:")
            + delete_zero_or_one_space
            + pynutil.delete("true")
            + delete_zero_or_one_space,
            0,
            1,
        ).optimize()

        key_first = (
            drop_preserve_order
            + key_cardinal
            + delete_zero_or_one_space
            + insert_space
            + integer
            + drop_preserve_order
        ).optimize()

        numeral_first = (
            drop_preserve_order
            + integer
            + delete_zero_or_one_space
            + insert_space
            + key_cardinal
            + drop_preserve_order
        ).optimize()

        glued_ordinal = (
            drop_preserve_order
            + ignore_integer
            + delete_zero_or_one_space
            + default_ordinal
            + pynini.closure(delete_zero_or_one_space + insert_space + key_cardinal, 0, 1)
            + drop_preserve_order
        ).optimize()

        graph = pynini.union(key_first, numeral_first, glued_ordinal).optimize()

        self.fst = self.delete_tokens(graph).optimize()
