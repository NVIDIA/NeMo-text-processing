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
from nemo_text_processing.text_normalization.base.graph_utils import NEMO_ALPHA, TokenFst, get_abs_path, insert_space


class ElectronicFst(Electronic):
    """
    Finite state transducer for classifying 'electronic' semiotic classes, i.e.
    email address (which get converted to "username" and "domain" fields),
    and URLS (which get converted to a "protocol" field).
        e.g. c d f um arroba a b c ponto e d u -> tokens { electronic { username: "cdf1" domain: "abc.edu" } }
        e.g. dáblio dáblio dáblio a b c ponto e d u -> tokens { electronic { protocol: "www.abc.edu" } }
    """

    layout = [["protocol"], ["username", "domain"]]

    def __init__(self, weight: float = 0):
        super().__init__(name="electronic", weight=weight)

        delete_extra_space = pynutil.delete(" ")
        alpha_num = (
            NEMO_ALPHA
            | pynini.string_file(
                get_abs_path(
                    "nemo_text_processing.text_normalization.lang.pt.inverse_normalizer", "data/numbers/digit.tsv"
                )
            )
            | pynini.string_file(
                get_abs_path(
                    "nemo_text_processing.text_normalization.lang.pt.inverse_normalizer", "data/numbers/zero.tsv"
                )
            )
        )

        symbols = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.pt.inverse_normalizer", "data/electronic/symbols.tsv"
            )
        ).invert()

        accepted_username = alpha_num | symbols
        process_dot = pynini.cross("ponto", ".")
        username = (
            pynutil.insert("username: \"")
            + alpha_num
            + delete_extra_space
            + pynini.closure(accepted_username + delete_extra_space)
            + alpha_num
            + pynutil.insert("\"")
        )
        single_alphanum = pynini.closure(alpha_num + delete_extra_space) + alpha_num
        server = (
            single_alphanum
            | pynini.string_file(
                get_abs_path(
                    "nemo_text_processing.text_normalization.lang.pt.inverse_normalizer",
                    "data/electronic/server_name.tsv",
                )
            ).invert()
        )
        domain = (
            single_alphanum
            | pynini.string_file(
                get_abs_path(
                    "nemo_text_processing.text_normalization.lang.pt.inverse_normalizer", "data/electronic/domain.tsv"
                )
            ).invert()
        )
        domain_graph = (
            pynutil.insert("domain: \"")
            + server
            + delete_extra_space
            + process_dot
            + delete_extra_space
            + domain
            + pynutil.insert("\"")
        )
        graph = (
            username + delete_extra_space + pynutil.delete("arroba") + insert_space + delete_extra_space + domain_graph
        )

        ############# url ###
        protocol_end = pynini.cross(pynini.union("www", "w w w", "dáblio dáblio dáblio"), "www")
        protocol_start = pynini.cross(pynini.union("http", "h t t p", "agá tê tê pê"), "http")
        protocol_start |= pynini.cross(pynini.union("https", "h t t p s", "agá tê tê pê ésse"), "https")
        protocol_start += pynini.cross(" dois pontos barra barra ", "://")

        # e.g. .com, .es
        ending = (
            delete_extra_space
            + symbols
            + delete_extra_space
            + (domain | pynini.closure(accepted_username + delete_extra_space) + accepted_username)
        )

        protocol = (
            pynini.closure(protocol_start, 0, 1)
            + protocol_end
            + delete_extra_space
            + process_dot
            + delete_extra_space
            + (pynini.closure(delete_extra_space + accepted_username, 1) | server)
            + pynini.closure(ending, 1)
        )
        protocol = pynutil.insert("protocol: \"") + protocol + pynutil.insert("\"")
        graph |= protocol
        ########

        final_graph = self.add_tokens(graph)
        self.fst = final_graph.optimize()
