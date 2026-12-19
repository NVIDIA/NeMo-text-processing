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

from nemo_text_processing import logger
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_DIGIT_ARABIC,
    NEMO_NOT_SPACE,
    NEMO_SIGMA,
    NEMO_SPACE,
    TokenFst,
    delete_space,
    get_abs_path,
    insert_space,
)
from nemo_text_processing.text_normalization.base.taggers.electronic import at, period
from nemo_text_processing.text_normalization.base import Electronic


class ElectronicFst(Electronic):
    """
    Finite state transducer (FST) for classifying **electronic expressions** such as
    email addresses, URLs, and domain names in Korean.

    Example conversions:
        - abc@nvidia.co.kr  →  electronic { username: "abc" domain: "nvidia.co.kr" }
        - www.nvidia.com    →  electronic { domain: "www.nvidia.com" }
        - https://nvidia.com → electronic { protocol: "HTTPS colon slash slash" domain: "nvidia.com" }
        - 1234-5678-9012-3456 → electronic { protocol: "credit card" domain: "1234567890123456" }

    Args:
        cardinal:  FST for digit/number verbalization (used for numeric parts if non-deterministic).
        deterministic:  If True, provides a single transduction path; otherwise allows multiple.
        weight: the grammar's weight in a UnionFst's union
    """

    def __init__(self, cardinal: TokenFst, deterministic: bool = True, weight: float = 0):
        super().__init__(name="electronic", deterministic=deterministic, weight=weight)

        # ---------- Basic character ranges and symbols ----------
        LOWER = pynini.union(*[pynini.accep(c) for c in "abcdefghijklmnopqrstuvwxyz"])
        UPPER = pynini.union(*[pynini.accep(c) for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"])
        ASCII_LETTER = (LOWER | UPPER).optimize()
        ASCII_ALNUM = (ASCII_LETTER | NEMO_DIGIT_ARABIC).optimize()

        HYPHEN = pynini.accep("-")
        SLASH = pynini.accep("/")

        # Handle numeric reading mode (only for non-deterministic mode)
        numbers = NEMO_DIGIT_ARABIC
        if not deterministic and hasattr(cardinal, "long_numbers"):
            numbers = insert_space + cardinal.long_numbers + insert_space
        elif not deterministic:
            logger.warning("ko CardinalFst has no long_numbers; ElectronicFst reads digits deterministically.")

        # ---------- Load resources ----------
        cc_cues = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.ko.normalizer", "data/electronic/cc_cues.tsv")
        )
        accepted_symbols = pynini.project(
            pynini.string_file(
                get_abs_path(
                    "nemo_text_processing.text_normalization.lang.ko.normalizer", "data/electronic/symbol.tsv"
                )
            ),
            "input",
        )
        graph_symbols = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.ko.normalizer", "data/electronic/symbol.tsv")
        ).optimize()

        # ---------- Username ----------
        # Exclude '@' from username
        username_symbols = pynini.difference(accepted_symbols, at)
        # Start with alphanumeric and allow symbols/numbers repeatedly
        username_core = ASCII_ALNUM + pynini.closure(ASCII_ALNUM | numbers | username_symbols)
        username = pynutil.insert('username: "') + username_core + pynutil.insert('"') + pynini.cross("@", NEMO_SPACE)

        # ---------- Domain ----------
        # Simplified RFC: label = [A-Za-z0-9-]+ , TLD = '.' [A-Za-z0-9]{2,}
        label = pynini.closure(ASCII_ALNUM | HYPHEN, 1)
        tld = period + pynini.closure(ASCII_ALNUM, 2)
        # Domain can be (label + TLD) or TLD only (e.g., ".com")
        domain_core = (label + pynini.closure(tld, 1)) | tld

        # Optional path after domain (e.g., /path)
        path_segment = pynini.closure(NEMO_NOT_SPACE, 1)  # at least one non-space character
        path = SLASH + path_segment  # /<segment>
        optional_path = pynini.closure(path, 0, 1)  # optional path

        domain_with_opt_path = domain_core + optional_path

        domain_graph_with_class_tags = (
            pynutil.insert('domain: "') + domain_with_opt_path.optimize() + pynutil.insert('"')
        )

        # ---------- protocol ----------
        protocol_symbols = pynini.closure((graph_symbols | pynini.cross(":", "colon")) + insert_space)
        protocol_start = (pynini.cross("https", "HTTPS ") | pynini.cross("http", "HTTP ")) + (
            pynini.accep("://") @ protocol_symbols
        )
        protocol_file_start = pynini.accep("file") + insert_space + (pynini.accep(":///") @ protocol_symbols)
        protocol_end = pynutil.add_weight(pynini.cross("www", "WWW ") + pynini.accep(".") @ protocol_symbols, -1000)
        protocol = protocol_file_start | protocol_start | protocol_end | (protocol_start + protocol_end)
        protocol = pynutil.insert('protocol: "') + protocol + pynutil.insert('"')

        # ---------- Combine all graphs ----------
        graph = pynini.Fst()  # empty

        # (1) Email pattern
        email_guard = NEMO_SIGMA + at + NEMO_SIGMA + period + NEMO_SIGMA
        graph |= pynini.compose(email_guard, username + domain_graph_with_class_tags)

        # (2) Domain only (without protocol))
        # Domain core graph
        graph_domain = (pynutil.insert('domain: "') + domain_core + pynutil.insert('"')).optimize()
        graph |= graph_domain

        known_extensions = pynini.project(
            pynini.string_file(
                get_abs_path(
                    "nemo_text_processing.text_normalization.lang.ko.normalizer", "data/electronic/extensions.tsv"
                )
            ),
            "input",
        )

        filename_stem = pynini.closure(
            pynini.difference(NEMO_NOT_SPACE, pynini.union(SLASH, period)),
            1,
        )

        file_with_extension = filename_stem + known_extensions

        graph |= (pynutil.insert('domain: "') + file_with_extension + pynutil.insert('"')).optimize()

        # (3) URL with protocol
        graph |= protocol + insert_space + domain_graph_with_class_tags

        # (4) Credit card pattern: cue + 4–16 digits
        if deterministic:
            cc_digits = pynini.closure(NEMO_DIGIT_ARABIC, 4, 16)
            cc_phrases = (
                pynutil.insert('protocol: "')
                + cc_cues
                + pynutil.insert('" domain: "')
                + pynini.closure(delete_space)
                + cc_digits
                + pynutil.insert('"')
            )
            graph |= cc_phrases

            four = pynini.closure(NEMO_DIGIT_ARABIC, 4, 4)
            sep_token = pynini.union(HYPHEN, NEMO_SPACE)
            cc16_grouped = (four + pynini.cross(sep_token, " ")) ** 3 + four
            cc16_grouped = cc16_grouped + pynini.closure(delete_space)

            cc16_no_cue = (
                pynutil.insert('protocol: "신용카드 " ')
                + pynutil.insert('domain: "')
                + cc16_grouped
                + pynutil.insert('"')
            )

            # Give it higher priority over Date FST
            cc16_no_cue = pynutil.add_weight(cc16_no_cue.optimize(), -1.0)

            graph |= cc16_no_cue

        final_graph = self.add_tokens(graph)
        self.fst = final_graph.optimize()
