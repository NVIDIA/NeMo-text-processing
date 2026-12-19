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
    NEMO_ALPHA,
    NEMO_DIGIT_ARABIC,
    TokenFst,
    get_abs_path,
    insert_space,
    load_labels,
)
from nemo_text_processing.text_normalization.base.taggers.electronic import period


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
        ["username", "preserve_order"],
    ]

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="electronic", deterministic=deterministic, weight=weight)

        symbols = [
            x[0]
            for x in load_labels(
                get_abs_path(
                    "nemo_text_processing.text_normalization.lang.de.normalizer", "data/electronic/symbols.tsv"
                )
            )
        ]
        symbols = pynini.union(*symbols)
        # all symbols
        symbols_no_period = pynini.difference(symbols, period)  # alphabet of accepted symbols excluding the '.'
        accepted_characters = pynini.closure(
            (NEMO_ALPHA | NEMO_DIGIT_ARABIC | symbols_no_period), 1
        )  # alphabet of accepted chars excluding the '.'
        all_characters = pynini.closure(
            (NEMO_ALPHA | NEMO_DIGIT_ARABIC | symbols), 1
        )  # alphabet of accepted chars including the '.'

        # domains
        domain = period + accepted_characters
        domain_graph = (
            pynutil.insert('domain: "')
            + (accepted_characters + pynini.closure(domain, 1))
            + pynini.accep(period).ques
            + pynutil.insert('"')
        )

        # email
        username = pynutil.insert('username: "') + all_characters + pynutil.insert('"') + pynini.cross("@", " ")
        email = username + domain_graph

        # social media tags
        tag = (
            pynini.cross("@", "")
            + pynutil.insert('username: "')
            + (accepted_characters | (accepted_characters + pynini.closure(domain, 1)))
            + pynini.accep(period).ques
            + pynutil.insert('"')
        )

        # url
        protocol_start = pynini.accep("https://") | pynini.accep("http://")
        protocol_end = pynini.accep("www.")
        protocol = protocol_start | protocol_end | (protocol_start + protocol_end)
        protocol = pynutil.insert('protocol: "') + protocol + pynutil.insert('"')
        url = protocol + insert_space + (domain_graph)

        graph = url | domain_graph | email | tag
        self.graph = graph

        final_graph = self.add_tokens(self.graph + pynutil.insert(" preserve_order: true"))
        self.fst = final_graph.optimize()
