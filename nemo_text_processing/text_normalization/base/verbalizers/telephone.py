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
    MIN_NEG_WEIGHT,
    NEMO_NOT_QUOTE,
    NEMO_SPACE,
    TokenFst,
    delete_double_quote,
    delete_field,
    delete_space,
    insert_space,
)
from nemo_text_processing.text_normalization.base import Telephone


class TelephoneFst(Telephone):
    """
    Finite state transducer for verbalizing a telephone number whose tagger already wrote the spoken parts, e.g.
        telephone { country_code: "one" number_part: "one two three, one two three, five six seven eight" extension: "one" }
        -> one, one two three, one two three, five six seven eight, one

    Args:
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["country_code", "number_part"],
        ["country_code", "number_part", "extension"],
        ["country_code", "number_part", "extension", "field_order"],
        ["country_code", "number_part", "extension", "field_order", "preserve_order"],
        ["country_code", "number_part", "extension", "preserve_order"],
        ["country_code", "number_part", "extension", "preserve_order", "field_order"],
        ["country_code", "number_part", "field_order"],
        ["country_code", "number_part", "field_order", "preserve_order"],
        ["country_code", "number_part", "preserve_order"],
        ["country_code", "number_part", "preserve_order", "field_order"],
        ["number_part"],
        ["number_part", "extension"],
        ["number_part", "extension", "field_order"],
        ["number_part", "extension", "field_order", "preserve_order"],
        ["number_part", "extension", "preserve_order"],
        ["number_part", "extension", "preserve_order", "field_order"],
        ["number_part", "field_order"],
        ["number_part", "field_order", "preserve_order"],
        ["number_part", "preserve_order"],
        ["number_part", "preserve_order", "field_order"],
    ]

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="telephone", deterministic=deterministic, weight=weight)
        optional_country_code = pynini.closure(
            pynutil.delete("country_code: \"")
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
            + pynini.closure(delete_space)
            + insert_space,
            0,
            1,
        )
        number_part = (
            pynutil.delete("number_part: \"")
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + pynini.closure(pynutil.add_weight(pynutil.delete(NEMO_SPACE), MIN_NEG_WEIGHT), 0, 1)
            + delete_double_quote
        )
        optional_extension = pynini.closure(
            pynini.closure(delete_space)
            + insert_space
            + pynutil.delete("extension: \"")
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote,
            0,
            1,
        )
        graph = delete_field(optional_country_code + number_part + optional_extension, "preserve_order")
        self.fst = self.delete_tokens(graph).optimize()
