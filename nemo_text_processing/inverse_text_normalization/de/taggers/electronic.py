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

from nemo_text_processing.inverse_text_normalization.de.graph_utils import (
    MIN_POS_WEIGHT,
    NEMO_ALPHA,
    GraphFst,
    insert_space,
)
from nemo_text_processing.inverse_text_normalization.de.utils import get_abs_path


class ElectronicFst(GraphFst):
    """
    Finite state transducer for classifying electronic: as URLs, email addresses, etc.
        e.g. c d f eins at a b c punkt e d u -> electronic { username: "cdf1" domain: "abc.edu" }
        e.g. w w w punkt a b c punkt com -> electronic { protocol: "www.abc.com" }
    """

    def __init__(self):
        super().__init__(name="electronic", kind="classify")

        delete_extra_space = pynutil.delete(" ")

        num = pynini.string_file(get_abs_path("data/numbers/digits.tsv")) | pynini.string_file(
            get_abs_path("data/numbers/zero.tsv")
        )
        alpha_num = (NEMO_ALPHA | num).optimize()

        symbols = pynini.string_file(get_abs_path("data/electronic/symbols.tsv")).invert()
        accepted_username = alpha_num | symbols
        url_symbols = pynini.string_file(get_abs_path("data/electronic/symbols_short.tsv")).invert()

        def spoken_for(symbol):
            return pynini.project(pynini.compose(symbols, pynini.accep(symbol)), "input").optimize()

        process_dot = pynini.compose(symbols, pynini.accep("."))
        alternative_dot = (
            pynini.closure(delete_extra_space, 0, 1) + pynini.accep(".") + pynini.closure(delete_extra_space, 0, 1)
        )

        username = (alpha_num + pynini.closure(delete_extra_space + accepted_username)) | pynutil.add_weight(
            pynini.closure(NEMO_ALPHA, 1), weight=MIN_POS_WEIGHT
        )
        username = pynutil.insert("username: \"") + username + pynutil.insert("\"")

        single_alphanum = pynini.closure(alpha_num + delete_extra_space) + alpha_num
        server_names = pynini.string_file(get_abs_path("data/electronic/server_name.tsv")).invert()
        server = single_alphanum | server_names | pynini.closure(NEMO_ALPHA, 2)

        domain = pynini.string_file(get_abs_path("data/electronic/domain.tsv"))
        domain = pynutil.add_weight(single_alphanum, weight=-MIN_POS_WEIGHT) | domain | pynini.closure(NEMO_ALPHA, 2)

        domain_graph = (
            pynutil.insert("domain: \"")
            + server
            + ((delete_extra_space + process_dot + delete_extra_space) | alternative_dot)
            + domain
            + pynutil.insert("\"")
        )

        at = spoken_for("@")
        graph = username + delete_extra_space + pynutil.delete(at) + insert_space + delete_extra_space + domain_graph

        # url
        protocol_end = pynutil.add_weight(
            pynini.string_file(get_abs_path("data/electronic/protocol_end.tsv")).invert(), MIN_POS_WEIGHT
        )
        protocol_start = pynutil.add_weight(
            pynini.string_file(get_abs_path("data/electronic/protocol_start.tsv")).invert(), MIN_POS_WEIGHT
        )
        colon, slash = spoken_for(":"), spoken_for("/")
        separator = (
            pynini.closure(pynini.accep(" "), 0, 1)
            + colon
            + " "
            + slash
            + " "
            + slash
            + pynini.closure(pynini.accep(" "), 0, 1)
        )
        protocol_start += pynini.cross(separator.optimize(), "://")
        protocol_start = pynutil.add_weight(protocol_start, -0.01)

        # e.g. .com, .de
        ending = (
            delete_extra_space
            + url_symbols
            + delete_extra_space
            + (domain | pynini.closure(accepted_username + delete_extra_space) + accepted_username)
        )

        protocol_default = (
            (
                (pynini.closure(delete_extra_space + accepted_username, 1) | server)
                | pynutil.add_weight(pynini.closure(NEMO_ALPHA, 1), weight=0.001)
            )
            + pynini.closure(ending, 1)
        ).optimize()

        protocol = (
            pynini.closure(protocol_start, 0, 1)
            + protocol_end
            + delete_extra_space
            + process_dot
            + delete_extra_space
            + protocol_default
        ).optimize()
        protocol |= pynini.closure(protocol_end + delete_extra_space + process_dot, 0, 1) + protocol_default
        protocol |= protocol_start + protocol_default

        protocol = pynutil.insert("protocol: \"") + protocol + pynutil.insert("\"")
        graph |= protocol

        final_graph = self.add_tokens(graph)
        self.fst = final_graph.optimize()
