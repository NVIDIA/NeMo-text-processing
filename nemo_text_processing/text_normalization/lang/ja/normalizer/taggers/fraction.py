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
    get_abs_path,
    insert_space,
    load_labels,
)
from nemo_text_processing.text_normalization.base import Fraction


class FractionFst(Fraction):
    """
    Finite state transducer for classifying fractions, e.g.
    1/2 -> tokens { fraction { denominator: "二" numerator: "一"} }
    1と3/4 -> fraction { integer: "一" denominator: "四" numerator: "三" }
    一と四分の三 -> fraction { integer: "1" denominator: "4" numerator: "3" }
    ルート三分の一 -> fraction { denominator: "√3" numerator: "1" }
    一点六五分の五十 -> fraction { denominator: "1.65" numerator: "50" }
    マイナス1/2 -> tokens { fraction { denominator: "二" numerator: "一"} }

    Args:
        cardinal: CardinalFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["denominator", "morphosyntactic_features", "numerator"],
        ["integer_part", "denominator", "morphosyntactic_features", "numerator"],
        ["integer_part", "numerator", "denominator"],
        ["negative", "denominator", "morphosyntactic_features", "numerator"],
        ["negative", "integer_part", "denominator", "morphosyntactic_features", "numerator"],
        ["negative", "integer_part", "numerator", "denominator"],
        ["negative", "numerator", "denominator"],
        ["numerator", "denominator"],
    ]

    def __init__(self, cardinal: TokenFst, deterministic: bool = True, weight: float = 0):
        super().__init__(name="fraction", deterministic=deterministic, weight=weight)

        cardinal = cardinal.just_cardinals
        graph_digit = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.ja.normalizer", "data/numbers/digit.tsv")
        )
        graph_zero = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.ja.normalizer", "data/numbers/zero.tsv")
        )
        markers = dict(
            load_labels(
                get_abs_path("nemo_text_processing.text_normalization.lang.ja.normalizer", "data/fraction/marker.tsv")
            )
        )
        decimal_point = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.ja.normalizer", "data/numbers/decimal_point.tsv"
            )
        )
        sign = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.ja.normalizer", "data/numbers/sign.tsv")
        )

        slash = pynutil.delete("/")
        morphemes = pynini.accep(markers["fraction"])
        root = pynini.accep(markers["root_written"])
        mixed = pynini.accep(markers["mixed"])

        decimal_number = (
            cardinal + decimal_point + pynini.closure(pynini.closure(graph_digit) | pynini.closure(graph_zero))
        )

        integer_component = (
            pynutil.insert('integer_part: "')
            + (cardinal | (root + cardinal) | decimal_number | (root + decimal_number))
            + pynutil.insert('"')
        )
        integer_component_with_char = (
            pynutil.insert('integer_part: "')
            + ((cardinal | (root + cardinal) | decimal_number | (root + decimal_number)) + mixed)
            + pynutil.insert('"')
            + insert_space
        )
        denominator_component = (
            pynutil.insert('denominator: "')
            + (cardinal | (root + cardinal) | decimal_number | (root + decimal_number))
            + pynutil.insert('"')
        )
        numerator_component = (
            pynutil.insert('numerator: "')
            + (cardinal | (root + cardinal) | decimal_number | (root + decimal_number))
            + pynutil.insert('"')
        )

        # 3/4, 1 3/4, 1と3/4, -3/4, -1 3/4, 1と3/4, √1と3/4 and any combination of root number, cardinal number and decimal number
        graph_fraction_slash = (
            pynini.closure(
                (integer_component + pynini.accep(NEMO_SPACE)) | (integer_component_with_char + insert_space),
                0,
                1,
            )
            + numerator_component
            + slash
            + insert_space
            + denominator_component
        )

        # 4分の3 -4分の3 and any combs
        graph_fraction_word = (
            pynini.closure(
                (integer_component + pynini.accep(NEMO_SPACE) | integer_component_with_char + insert_space),
                0,
                1,
            )
            + denominator_component
            + insert_space
            + pynutil.insert('morphosyntactic_features: "')
            + morphemes
            + pynutil.insert('"')
            + insert_space
            + numerator_component
        )

        optional_sign = pynutil.insert('negative: "') + sign + pynutil.insert('"')

        self.graph = (graph_fraction_slash | graph_fraction_word).optimize()
        graph_fraction_slash_sigh = pynini.closure(optional_sign + insert_space, 0, 1) + self.graph

        graph = graph_fraction_slash_sigh  # |

        final_graph = self.add_tokens(graph)
        self.fst = final_graph.optimize()
