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
    NEMO_SPACE,
    TokenFst,
    get_abs_path,
    insert_space,
    load_labels,
)
from nemo_text_processing.text_normalization.base.taggers.electronic import (
    at,
    domain_string,
    http,
    https,
    period,
    protocol_string,
    username_string,
    www,
)


class ElectronicFst(Electronic):
    """
    Finite state transducer for classifying electronic strings in pt-BR:
        abc@hotmail.com -> electronic { username: "abc" domain: "hotmail.com" preserve_order: true }
        https://www.abc.com -> electronic { protocol: "https://www." domain: "abc.com" preserve_order: true }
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
                    "nemo_text_processing.text_normalization.lang.pt.normalizer", "data/electronic/symbols.tsv"
                )
            )
        ]
        symbols = pynini.union(*symbols)
        symbols_no_full_stop = pynini.difference(symbols, period)
        accepted_characters = pynini.closure((NEMO_ALPHA | NEMO_DIGIT_ARABIC | symbols_no_full_stop), 1)
        all_characters = pynini.closure((NEMO_ALPHA | NEMO_DIGIT_ARABIC | symbols), 1)

        domain_component = period + accepted_characters
        domain_graph = (
            pynutil.insert(domain_string + ': "')
            + (accepted_characters + pynini.closure(domain_component, 1))
            + pynutil.insert('"')
        )

        username = (
            pynutil.insert(username_string + ': "')
            + all_characters
            + pynutil.insert('"')
            + pynini.cross(at, NEMO_SPACE)
        )
        email = username + domain_graph

        social_tag = (
            pynini.cross(at, "")
            + pynutil.insert(username_string + ': "')
            + (accepted_characters | (accepted_characters + pynini.closure(domain_component, 1)))
            + pynutil.insert('"')
        )

        protocol_start = pynini.accep(https + "://") | pynini.accep(http + "://")
        protocol_end = pynini.accep(www + ".")
        if not deterministic:
            protocol_end |= pynini.cross(www + ".", "dáblio dáblio dáblio.")

        protocol = protocol_start | protocol_end | (protocol_start + protocol_end)
        protocol = pynutil.insert(protocol_string + ': "') + protocol + pynutil.insert('"')
        url = protocol + insert_space + domain_graph

        graph = url | domain_graph | email | social_tag
        self.graph = graph

        final_graph = self.add_tokens(self.graph + pynutil.insert(" preserve_order: true"))
        self.fst = final_graph.optimize()
