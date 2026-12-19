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
    MIN_NEG_WEIGHT,
    MIN_POS_WEIGHT,
    NEMO_ALPHA,
    NEMO_DIGIT_ARABIC,
    NEMO_NOT_SPACE,
    NEMO_SIGMA,
    NEMO_UPPER,
    TO_UPPER,
    TokenFst,
    get_abs_path,
    insert_space,
)
from nemo_text_processing.text_normalization.base.taggers.electronic import period


class ElectronicFst(Electronic):
    """
    Finite state transducer for classifying electronic: as URLs, email addresses, etc.
        e.g. cdf1@abc.edu -> tokens { electronic { username: "cdf1" domain: "abc.edu" } }

    Args:
        cardinal: CardinalFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [["domain"], ["protocol", "domain"], ["username", "domain"]]

    def __init__(self, cardinal: TokenFst, deterministic: bool = True, weight: float = 0):
        super().__init__(name="electronic", deterministic=deterministic, weight=weight)

        if deterministic:
            numbers = NEMO_DIGIT_ARABIC
        else:
            numbers = insert_space + cardinal.long_numbers + insert_space

        cc_cues = pynutil.add_weight(
            pynini.string_file(
                get_abs_path(
                    "nemo_text_processing.text_normalization.lang.en.normalizer", "data/electronic/cc_cues.tsv"
                )
            ),
            MIN_NEG_WEIGHT,
        )

        cc_cues = pynutil.add_weight(
            pynini.string_file(
                get_abs_path(
                    "nemo_text_processing.text_normalization.lang.en.normalizer", "data/electronic/cc_cues.tsv"
                )
            ),
            MIN_NEG_WEIGHT,
        )

        accepted_symbols = pynini.project(
            pynini.string_file(
                get_abs_path(
                    "nemo_text_processing.text_normalization.lang.en.normalizer", "data/electronic/symbol.tsv"
                )
            ),
            "input",
        )

        accepted_common_domains = pynini.project(
            pynini.string_file(
                get_abs_path(
                    "nemo_text_processing.text_normalization.lang.en.normalizer", "data/electronic/domain.tsv"
                )
            ),
            "input",
        )

        dict_words = pynutil.add_weight(
            pynini.string_file(
                get_abs_path("nemo_text_processing.text_normalization.lang.en.normalizer", "data/electronic/words.tsv")
            ),
            MIN_NEG_WEIGHT,
        )

        dict_words_without_delimiter = dict_words + pynini.closure(
            pynutil.add_weight(insert_space + dict_words, MIN_NEG_WEIGHT),
            1,
        )
        dict_words_graph = dict_words_without_delimiter | dict_words

        # Prefer complete dictionary words over partial matches such as "proGRAM".
        spelled_letters = pynutil.add_weight(TO_UPPER, MIN_POS_WEIGHT) if deterministic else TO_UPPER

        all_accepted_symbols_start = (
            dict_words_graph | pynini.closure(spelled_letters) | pynini.closure(NEMO_UPPER) | accepted_symbols
        ).optimize()

        all_accepted_symbols_end = (
            dict_words_graph
            | numbers
            | pynini.closure(spelled_letters)
            | pynini.closure(NEMO_UPPER)
            | accepted_symbols
        ).optimize()

        graph_symbols = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.en.normalizer", "data/electronic/symbol.tsv")
        ).optimize()

        username = (NEMO_ALPHA | dict_words_graph) + pynini.closure(
            NEMO_ALPHA | numbers | accepted_symbols | dict_words_graph
        )

        username = pynutil.insert('username: "') + username + pynutil.insert('"') + pynini.cross("@", " ")

        domain_graph = all_accepted_symbols_start + pynini.closure(
            all_accepted_symbols_end | pynutil.add_weight(accepted_common_domains, MIN_NEG_WEIGHT)
        )

        protocol_symbols = pynini.closure((graph_symbols | pynini.cross(":", "colon")) + insert_space)

        protocol_start = (pynini.cross("https", "HTTPS ") | pynini.cross("http", "HTTP ")) + (
            pynini.accep("://") @ protocol_symbols
        )

        protocol_file_start = pynini.accep("file") + insert_space + (pynini.accep(":///") @ protocol_symbols)

        protocol_end = pynutil.add_weight(pynini.cross("www", "WWW ") + pynini.accep(".") @ protocol_symbols, -1000)

        protocol = protocol_file_start | protocol_start | protocol_end | (protocol_start + protocol_end)

        domain_graph_with_class_tags = (
            pynutil.insert('domain: "')
            + pynini.compose(
                NEMO_ALPHA + pynini.closure(NEMO_NOT_SPACE) + (NEMO_ALPHA | NEMO_DIGIT_ARABIC | pynini.accep("/")),
                domain_graph,
            ).optimize()
            + pynutil.insert('"')
        )

        protocol = pynutil.insert('protocol: "') + pynutil.add_weight(protocol, MIN_NEG_WEIGHT) + pynutil.insert('"')

        # email
        graph = pynini.compose(
            NEMO_SIGMA + pynini.accep("@") + NEMO_SIGMA + pynini.accep(".") + NEMO_SIGMA,
            username + domain_graph_with_class_tags,
        )

        dollar_accep = pynini.accep("$")  # Include for the correct transduction of the money graph
        excluded_symbols = period | dollar_accep | pynini.accep(",")
        filtered_symbols = pynini.difference(accepted_symbols, excluded_symbols)
        accepted_characters = NEMO_ALPHA | NEMO_DIGIT_ARABIC | filtered_symbols
        domain_component = period + pynini.closure(accepted_characters, 2)
        graph_domain = pynutil.add_weight(
            pynutil.insert('domain: "')
            + (pynini.closure(accepted_characters, 1) + pynini.closure(domain_component, 1))
            + pynutil.insert('"'),
            0.1,
        ).optimize()

        graph |= pynutil.add_weight(graph_domain, MIN_NEG_WEIGHT)

        # www.abc.com/sdafsdf, or https://www.abc.com/asdfad or www.abc.abc/asdfad
        graph |= protocol + insert_space + domain_graph_with_class_tags

        # recursively handles the "/" in strings like:
        # update/upgrade -> update slash upgrade
        # update/upgrade/downgrade -> update slash upgrade slash downgrade

        slash_string = (
            pynini.accep(" ").ques + pynini.accep("/") + pynini.accep(" ").ques + pynini.closure(NEMO_ALPHA, 1)
        )

        graph |= (
            pynutil.insert('domain: "')
            + (pynini.closure(NEMO_ALPHA, 1) - "and")
            + pynini.closure(slash_string, 1)
            + pynutil.insert('"')
        ).optimize()

        if deterministic:
            # credit card cues
            numbers = pynini.closure(NEMO_DIGIT_ARABIC, 4, 16)
            cc_phrases = (
                pynutil.insert('protocol: "') + cc_cues + pynutil.insert('" domain: "') + numbers + pynutil.insert('"')
            )
            graph |= cc_phrases

        if deterministic:
            # credit card cues
            numbers = pynini.closure(NEMO_DIGIT_ARABIC, 4, 16)
            cc_phrases = (
                pynutil.insert('protocol: "') + cc_cues + pynutil.insert('" domain: "') + numbers + pynutil.insert('"')
            )
            graph |= cc_phrases

        final_graph = self.add_tokens(graph)

        self.fst = final_graph.optimize()
