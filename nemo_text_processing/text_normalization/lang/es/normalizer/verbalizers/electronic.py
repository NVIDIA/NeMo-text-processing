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

from nemo_text_processing.text_normalization.base import Electronic
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_NOT_QUOTE,
    NEMO_SIGMA,
    NEMO_SPACE,
    TokenFst,
    delete_field,
    get_abs_path,
    insert_space,
)
from nemo_text_processing.text_normalization.base.taggers.electronic import (
    colon,
    domain_string,
    double_quotes,
    protocol_string,
    username_string,
)

digit_no_zero = pynini.invert(
    pynini.string_file(
        get_abs_path("nemo_text_processing.text_normalization.lang.es.normalizer", "data/numbers/digit.tsv")
    )
)
zero = pynini.invert(
    pynini.string_file(
        get_abs_path("nemo_text_processing.text_normalization.lang.es.normalizer", "data/numbers/zero.tsv")
    )
)

graph_symbols = pynini.string_file(
    get_abs_path("nemo_text_processing.text_normalization.lang.es.normalizer", "data/electronic/symbols.tsv")
)
server_common = pynini.string_file(
    get_abs_path("nemo_text_processing.text_normalization.lang.es.normalizer", "data/electronic/server_name.tsv")
)
domain_common = pynini.string_file(
    get_abs_path("nemo_text_processing.text_normalization.lang.es.normalizer", "data/electronic/domain.tsv")
)
arroba = "arroba"


class ElectronicFst(Electronic):
    """
    Finite state transducer for verbalizing electronic
        e.g. electronic { username: "abc" domain: "hotmail.com" } -> "a b c arroba hotmail punto com"
                                                           -> "a b c arroba h o t m a i l punto c o m"
                                                           -> "a b c arroba hotmail punto c o m"
                                                           -> "a b c at h o t m a i l punto com"
    Args:
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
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
        graph_digit_no_zero = (
            digit_no_zero @ pynini.cdrewrite(pynini.cross("un", "uno"), "", "", NEMO_SIGMA).optimize()
        )
        graph_digit = graph_digit_no_zero | zero

        def add_space_after_char():
            return pynini.closure(NEMO_NOT_QUOTE - pynini.accep(NEMO_SPACE) + insert_space) + (
                NEMO_NOT_QUOTE - pynini.accep(NEMO_SPACE)
            )

        verbalize_characters = pynini.cdrewrite(graph_symbols | graph_digit, "", "", NEMO_SIGMA)

        user_name = (
            pynutil.delete(username_string + colon + NEMO_SPACE + double_quotes)
            + add_space_after_char()
            + pynutil.delete(double_quotes)
        )
        user_name @= verbalize_characters

        convert_defaults = pynutil.add_weight(NEMO_NOT_QUOTE, weight=0.0001) | domain_common | server_common
        domain = convert_defaults + pynini.closure(insert_space + convert_defaults)
        domain @= verbalize_characters

        domain = (
            pynutil.delete(domain_string + colon + NEMO_SPACE + double_quotes) + domain + pynutil.delete(double_quotes)
        )
        protocol = (
            pynutil.delete(protocol_string + colon + NEMO_SPACE + double_quotes)
            + add_space_after_char() @ pynini.cdrewrite(graph_symbols, "", "", NEMO_SIGMA)
            + pynutil.delete(double_quotes)
        )

        self.graph = (pynini.closure(protocol + NEMO_SPACE, 0, 1) + domain) | (
            user_name + NEMO_SPACE + pynutil.insert(arroba + NEMO_SPACE) + domain
            | (pynutil.insert(arroba + NEMO_SPACE) + user_name)
        )

        delete_tokens = self.delete_tokens(delete_field(self.graph, "preserve_order"))
        self.fst = delete_tokens.optimize()
