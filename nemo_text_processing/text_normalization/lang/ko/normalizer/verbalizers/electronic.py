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

from nemo_text_processing.text_normalization.base import Electronic
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_CHAR,
    NEMO_DIGIT_ARABIC,
    NEMO_NOT_QUOTE,
    NEMO_SIGMA,
    TokenFst,
    delete_double_quote,
    delete_extra_space,
    delete_space,
    get_abs_path,
    insert_space,
)
from nemo_text_processing.text_normalization.lang.ko.graph_utils import KO_ALPHA


class ElectronicFst(Electronic):
    """
    Finite state transducer (FST) for verbalizing **electronic expressions** (email/URL/domain).

    Input tokens:
        tokens { electronic { username: "abc" domain: "abc.com" } }

    Example output (policy-dependent):
        abc 골뱅이 abc 닷컴

    Args:
        deterministic: If True, produce a single verbalization.
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [["domain"], ["protocol", "domain"], ["protocol", "username", "domain"], ["username", "domain"]]

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="electronic", deterministic=deterministic, weight=weight)

        # 1) Handle digits (0–9)
        graph_digit_no_zero = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.ko.normalizer", "data/number/digit.tsv")
        ).optimize()

        graph_zero = pynini.cross("0", "영")
        if not deterministic:
            graph_zero |= pynini.cross("0", "공")
        graph_digit = (graph_digit_no_zero | graph_zero).optimize()

        digit_inline_rewrite = pynini.cdrewrite(
            graph_digit,
            "",
            "",
            NEMO_SIGMA,
        )

        # 3) username part (add spaces between characters)
        raw_username = pynini.closure(NEMO_NOT_QUOTE, 1)

        user_name = (
            pynutil.delete("username:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + (raw_username @ digit_inline_rewrite)
            + delete_double_quote
        )

        # 4) domain part (handle common endings like .com → 닷컴)
        domain_common_pairs = (
            pynini.string_file(
                get_abs_path(
                    "nemo_text_processing.text_normalization.lang.ko.normalizer", "data/electronic/domain.tsv"
                )
            )
            | pynini.string_file(
                get_abs_path(
                    "nemo_text_processing.text_normalization.lang.ko.normalizer", "data/electronic/extensions.tsv"
                )
            )
        ).optimize()

        # Rewrite known domains (.com → 닷컴)
        tld_rewrite = pynini.cdrewrite(
            domain_common_pairs,
            "",
            "",
            NEMO_SIGMA,
        )
        # Add a space before “닷” if needed
        add_space_before_dot = pynini.cdrewrite(
            pynini.cross("닷", " 닷"),
            (KO_ALPHA | NEMO_DIGIT_ARABIC | NEMO_CHAR),
            "",
            NEMO_SIGMA,
        )

        raw_domain = pynini.closure(NEMO_NOT_QUOTE, 1)

        four = pynini.closure(NEMO_DIGIT_ARABIC, 4, 4)
        cc16_grouped = four + insert_space + four + insert_space + four + insert_space + four
        cc_domain = (cc16_grouped @ digit_inline_rewrite).optimize()

        domain = (
            pynutil.delete("domain:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + ((raw_domain @ digit_inline_rewrite) @ tld_rewrite @ add_space_before_dot)
            + pynini.closure(delete_space)
            + delete_double_quote
        ).optimize()

        # 6) protocol (like “https://” or “file:///”)
        protocol = (
            pynutil.delete('protocol: "') + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote + insert_space
        )

        protocol_raw = pynutil.delete('protocol: "') + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        cc_protocol_guard = pynini.accep("신용카드") + pynini.closure(NEMO_NOT_QUOTE, 0)
        cc_protocol = (protocol_raw @ cc_protocol_guard) + insert_space

        # Credit card case: "신용카드 ..." protocol + 16-digit domain grouped as 4-4-4-4
        cc_graph = (
            cc_protocol
            + pynini.closure(delete_space)
            + pynutil.delete("domain:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + cc_domain
            + delete_double_quote
            + pynini.closure(delete_space)
        ).optimize()

        # 7) Combine: optional protocol + optional username + domain
        default_graph = (
            pynini.closure(protocol + pynini.closure(delete_space), 0, 1)
            + pynini.closure(
                user_name + pynini.closure(delete_space) + pynutil.insert(" 골뱅이 ") + pynini.closure(delete_space),
                0,
                1,
            )
            + domain
            + pynini.closure(delete_space)
        ).optimize()

        graph = (cc_graph | default_graph) @ pynini.cdrewrite(delete_extra_space, "", "", NEMO_SIGMA)
        self.fst = self.delete_tokens(graph).optimize()
