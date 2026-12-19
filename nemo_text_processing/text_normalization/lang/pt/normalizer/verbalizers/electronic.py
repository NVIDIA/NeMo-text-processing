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

from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_NOT_QUOTE,
    NEMO_SIGMA,
    NEMO_SPACE,
    TokenFst,
    delete_double_quote,
    delete_field,
    get_abs_path,
    insert_space,
)
from nemo_text_processing.text_normalization.base import Electronic

digit_no_zero = pynini.string_file(
    get_abs_path("nemo_text_processing.text_normalization.lang.pt.normalizer", "data/numbers/digit.tsv")
)
zero = pynini.string_file(
    get_abs_path("nemo_text_processing.text_normalization.lang.pt.normalizer", "data/numbers/zero.tsv")
)
graph_symbols = pynini.string_file(
    get_abs_path("nemo_text_processing.text_normalization.lang.pt.normalizer", "data/electronic/symbols.tsv")
)
server_common = pynini.string_file(
    get_abs_path("nemo_text_processing.text_normalization.lang.pt.normalizer", "data/electronic/server_name.tsv")
)
domain_common = pynini.string_file(
    get_abs_path("nemo_text_processing.text_normalization.lang.pt.normalizer", "data/electronic/domain.tsv")
)
spoken_unit = pynini.string_file(
    get_abs_path(
        "nemo_text_processing.text_normalization.lang.pt.normalizer", "data/electronic/electronic_spoken_unit.tsv"
    )
)


class ElectronicFst(Electronic):
    """
    Finite state transducer for verbalizing electronic.
    """

    layout = [
        ["domain"],
        ["domain", "preserve_order"],
        ["protocol", "domain"],
        ["protocol", "domain", "preserve_order"],
        ["username"],
        ["username", "domain"],
        ["username", "domain", "preserve_order"],
        ["username", "preserve_order"],
    ]

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="electronic", deterministic=deterministic, weight=weight)

        graph_digit = digit_no_zero | zero

        def add_space_after_char():
            return pynini.closure(NEMO_NOT_QUOTE - pynini.accep(NEMO_SPACE) + insert_space) + (
                NEMO_NOT_QUOTE - pynini.accep(NEMO_SPACE)
            )

        verbalize_characters = pynini.cdrewrite(graph_symbols | graph_digit, "", "", NEMO_SIGMA)

        # Prefer whole tokens (server names, TLDs, company/common words) over letter-by-letter.
        user_segment = pynutil.add_weight(NEMO_NOT_QUOTE, weight=0.0001) | server_common | spoken_unit
        user_name = (
            pynutil.delete('username: "')
            + (user_segment + pynini.closure(insert_space + user_segment))
            + delete_double_quote
        )
        user_name @= verbalize_characters

        convert_defaults = (
            pynutil.add_weight(NEMO_NOT_QUOTE, weight=0.0001) | domain_common | server_common | spoken_unit
        )
        domain = convert_defaults + pynini.closure(insert_space + convert_defaults)
        domain @= verbalize_characters
        domain = pynutil.delete('domain: "') + domain + delete_double_quote

        protocol = (
            pynutil.delete('protocol: "')
            + add_space_after_char() @ pynini.cdrewrite(graph_symbols, "", "", NEMO_SIGMA)
            + delete_double_quote
        )

        self.graph = (pynini.closure(protocol + NEMO_SPACE, 0, 1) + domain) | (
            user_name + NEMO_SPACE + pynutil.insert("arroba" + NEMO_SPACE) + domain
            | (pynutil.insert("arroba" + NEMO_SPACE) + user_name)
        )

        self.fst = self.delete_tokens(delete_field(self.graph, "preserve_order")).optimize()
