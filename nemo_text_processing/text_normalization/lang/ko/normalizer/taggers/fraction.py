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

from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_SPACE,
    TokenFst,
    delete_space,
    get_abs_path,
    insert_space,
)
from nemo_text_processing.text_normalization.base import Fraction


class FractionFst(Fraction):
    """
    Finite state transducer for classifying Korean fractions, e.g.
    3/5 → tokens { fraction { numerator: "삼" denominator: "오" } }
    2과7/9 → tokens { fraction { integer_part: "이" numerator: "칠" denominator: "구" } }
    마이너스3/5 → tokens { fraction { negative: "마이너스" numerator: "삼" denominator: "오" } }
    """

    layout = [
        ["denominator", "morphosyntactic_features", "numerator"],
        ["integer_part", "denominator", "morphosyntactic_features", "numerator"],
        ["integer_part", "numerator", "denominator", "morphosyntactic_features"],
        ["negative", "denominator", "morphosyntactic_features", "numerator"],
        ["negative", "integer_part", "denominator", "morphosyntactic_features", "numerator"],
        ["negative", "integer_part", "numerator", "denominator", "morphosyntactic_features"],
        ["negative", "numerator", "denominator", "morphosyntactic_features"],
        ["numerator", "denominator", "morphosyntactic_features"],
    ]

    def __init__(self, cardinal: TokenFst, deterministic: bool = True, weight: float = 0):
        super().__init__(name="fraction", deterministic=deterministic, weight=weight)

        cardinal = cardinal.graph
        graph_digit = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.ko.normalizer", "data/number/digit.tsv")
        )
        graph_zero = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.ko.normalizer", "data/number/zero.tsv")
        )

        DOUBLE_QUOTE = '"'
        slash = pynutil.delete('/')
        root = pynini.accep('√')

        # Decimal number (e.g., 1.23 → 일점이삼)
        decimal_number = cardinal + pynini.cross(".", "점") + pynini.closure(graph_digit | graph_zero)

        # Accept cardinal / root + cardinal / decimal / root + decimal
        numeral = cardinal | (root + cardinal) | decimal_number | (root + decimal_number)

        # Integer part (e.g., 2과, 1와)
        integer_component = (
            pynutil.insert(f'integer_part: {DOUBLE_QUOTE}')
            + numeral
            + (pynini.accep("과") | pynini.accep("와"))
            + pynutil.insert(DOUBLE_QUOTE)
        )

        integer_component_with_space = integer_component + pynini.closure(delete_space) + insert_space

        # Denominator and numerator
        denominator_component = pynutil.insert(f'denominator: {DOUBLE_QUOTE}') + numeral + pynutil.insert(DOUBLE_QUOTE)

        numerator_component = pynutil.insert(f'numerator: {DOUBLE_QUOTE}') + numeral + pynutil.insert(DOUBLE_QUOTE)

        # Format 1: 3/4 style
        graph_fraction_slash = (
            pynini.closure(integer_component_with_space, 0, 1)
            + numerator_component
            + slash
            + insert_space
            + denominator_component
            + insert_space
            + pynutil.insert('morphosyntactic_features: "분의"')
        )

        # Format 2: Korean native "4분의3" style
        graph_fraction_word = (
            pynini.closure(integer_component_with_space, 0, 1)
            + denominator_component
            + pynutil.delete("분의")
            + insert_space
            + pynutil.insert('morphosyntactic_features: "분의"')
            + insert_space
            + numerator_component
        )

        # Optional particles following the fraction
        particle_subject = pynutil.insert('morphosyntactic_features: "분의_subject"') + (
            pynutil.delete("이") | pynutil.delete("가")
        )
        particle_topic = pynutil.insert('morphosyntactic_features: "분의_topic"') + (
            pynutil.delete("은") | pynutil.delete("는")
        )
        particle_object = pynutil.insert('morphosyntactic_features: "분의_object"') + (
            pynutil.delete("을") | pynutil.delete("를")
        )

        optional_particle = pynini.closure(
            insert_space + (particle_subject | particle_topic | particle_object),
            0,
            1,
        )

        # Optional minus sign
        optional_sign = (
            pynutil.insert(f'negative: {DOUBLE_QUOTE}')
            + (pynini.accep("마이너스") | pynini.cross("-", "마이너스"))
            + pynutil.insert(DOUBLE_QUOTE)
            + insert_space
        )

        # Combine full graph
        graph = pynini.closure(optional_sign, 0, 1) + (graph_fraction_slash | graph_fraction_word) + optional_particle
        self.graph = graph.optimize()
        final_graph = self.add_tokens(graph)
        self.fst = final_graph.optimize()
