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

from nemo_text_processing.text_normalization.base import Telephone
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_NOT_QUOTE,
    TokenFst,
    delete_double_quote,
    delete_field,
    delete_space,
    get_abs_path,
)
from nemo_text_processing.text_normalization.lang.ja.graph_utils import NEMO_NARROW_NON_BREAK_SPACE


class TelephoneFst(Telephone):
    """
    Finite state transducer for verbalizing Japanese telephone numbers.

    Example:
        telephone { number_part: "ゼロ九ゼロ 一二三四 五六七八" preserve_order: true }
        -> ゼロ九ゼロ、 一二三四、 五六七八
    """

    layout = [
        ["country_code", "number_part"],
        ["country_code", "number_part", "extension"],
        ["country_code", "number_part", "extension", "preserve_order"],
        ["country_code", "number_part", "preserve_order"],
        ["number_part"],
        ["number_part", "extension"],
        ["number_part", "extension", "preserve_order"],
        ["number_part", "preserve_order"],
    ]

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="telephone", deterministic=deterministic, weight=weight)

        country_code_prefix = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.ja.normalizer", "data/telephone/country_code_prefix.tsv"
            )
        )
        group_separator = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.ja.normalizer", "data/telephone/group_separator.tsv"
            )
        )
        extension_cue = pynini.project(
            pynini.string_file(
                get_abs_path(
                    "nemo_text_processing.text_normalization.lang.ja.normalizer", "data/telephone/extension.tsv"
                )
            ),
            "output",
        )
        country_code = (
            pynutil.delete('country_code: "')
            + pynutil.insert(country_code_prefix)
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )

        protected_space = pynutil.insert(NEMO_NARROW_NON_BREAK_SPACE)
        spoken_group_separator = pynutil.insert(group_separator) + protected_space
        number_group = pynini.closure(
            (NEMO_NOT_QUOTE - " ") | (pynutil.delete(" ") + spoken_group_separator),
            1,
        )
        number_part = pynutil.delete('number_part: "') + number_group + delete_double_quote

        extension = (
            pynutil.delete('extension: "')
            + pynutil.insert(extension_cue)
            + protected_space
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )
        optional_extension = pynini.closure(pynini.closure(delete_space) + spoken_group_separator + extension, 0, 1)

        graph = delete_field(
            ((country_code + pynini.closure(delete_space) + spoken_group_separator + number_part) | number_part)
            + optional_extension,
            "preserve_order",
        )

        self.fst = self.delete_tokens(graph).optimize()
