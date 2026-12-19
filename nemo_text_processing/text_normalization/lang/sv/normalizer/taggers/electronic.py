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
    NEMO_ALPHA,
    NEMO_DIGIT_ARABIC,
    TokenFst,
    get_abs_path,
    insert_space,
    load_labels,
)
from nemo_text_processing.text_normalization.base.taggers.electronic import period
from nemo_text_processing.text_normalization.base import Electronic


class ElectronicFst(Electronic):
    """
    Finite state transducer for classifying electronic: email addresses
        e.g. "abc@hotmail.com" -> electronic { username: "abc" domain: "hotmail.com" preserve_order: true }
        e.g. "www.abc.com/123" -> electronic { protocol: "www." domain: "abc.com/123" preserve_order: true }

    Args:
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["domain", "preserve_order"],
        ["protocol", "domain", "preserve_order"],
        ["username", "domain", "preserve_order"],
    ]

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="electronic", deterministic=deterministic, weight=weight)

        common_domains = [
            x[0]
            for x in load_labels(
                get_abs_path(
                    "nemo_text_processing.text_normalization.lang.sv.normalizer", "data/electronic/domain.tsv"
                )
            )
        ]
        symbols = [
            x[0]
            for x in load_labels(
                get_abs_path(
                    "nemo_text_processing.text_normalization.lang.sv.normalizer", "data/electronic/symbols.tsv"
                )
            )
        ]

        accepted_common_domains = pynini.union(*common_domains)
        accepted_symbols = pynini.union(*symbols) - period
        accepted_characters = pynini.closure(NEMO_ALPHA | NEMO_DIGIT_ARABIC | accepted_symbols)
        accepted_characters_with_dot = pynini.closure(NEMO_ALPHA | NEMO_DIGIT_ARABIC | accepted_symbols | period)

        # email
        username = (
            pynutil.insert("username: \"")
            + accepted_characters_with_dot
            + pynutil.insert("\"")
            + pynini.cross('@', ' ')
        )
        domain_graph = accepted_characters + period + accepted_characters
        domain_graph = pynutil.insert("domain: \"") + domain_graph + pynutil.insert("\"")
        domain_common_graph = (
            pynutil.insert("domain: \"")
            + accepted_characters
            + accepted_common_domains
            + pynini.closure((accepted_symbols | period) + pynini.closure(accepted_characters, 1), 0, 1)
            + pynutil.insert("\"")
        )
        graph = (username + domain_graph) | domain_common_graph

        # url
        protocol_start = pynini.accep("https://") | pynini.accep("http://")
        protocol_end = (
            pynini.accep("www.")
            if deterministic
            else pynini.accep("www.") | pynini.cross("www.", "dubbel ve dubbel ve dubbel ve.")
        )
        protocol = protocol_start | protocol_end | (protocol_start + protocol_end)
        protocol = pynutil.insert("protocol: \"") + protocol + pynutil.insert("\"")
        graph |= protocol + insert_space + (domain_graph | domain_common_graph)
        self.graph = graph

        final_graph = self.add_tokens(self.graph + pynutil.insert(" preserve_order: true"))
        self.fst = final_graph.optimize()
