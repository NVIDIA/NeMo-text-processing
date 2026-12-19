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

from nemo_text_processing.text_normalization.base import Decimal
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_DIGIT_ARABIC,
    TokenFst,
    delete_extra_space,
    delete_space,
    get_abs_path,
)


def get_quantity(decimal: 'pynini.FstLike', cardinal_up_to_million: 'pynini.FstLike') -> 'pynini.FstLike':
    """
    Returns FST that transforms either a cardinal or decimal followed by a quantity into a numeral,
    e.g. one million -> integer_part: "1" quantity: "million"
    e.g. one point five million -> integer_part: "1" fractional_part: "5" quantity: "million"

    Args:
        decimal: decimal FST
        cardinal_up_to_million: cardinal FST
    """
    numbers = cardinal_up_to_million @ (
        pynutil.delete(pynini.closure("0"))
        + pynini.difference(NEMO_DIGIT_ARABIC, "0")
        + pynini.closure(NEMO_DIGIT_ARABIC)
    )

    suffix = pynini.union(
        "milhão",
        "milhões",
        "bilhão",
        "bilhões",
        "trilhão",
        "trilhões",
        "quatrilhão",
        "quatrilhões",
        "quintilhão",
        "quintilhões",
        "sextilhão",
        "sextilhões",
    )
    res = (
        pynutil.insert("integer_part: \"")
        + numbers
        + pynutil.insert("\"")
        + delete_extra_space
        + pynutil.insert("quantity: \"")
        + suffix
        + pynutil.insert("\"")
    )
    res |= decimal + delete_extra_space + pynutil.insert("quantity: \"") + suffix + pynutil.insert("\"")
    return res


class DecimalFst(Decimal):
    """
    Finite state transducer for classifying decimal
        Decimal point is either "." or ",", determined by whether "ponto" or "vírgula" is spoken.
            e.g. menos um vírgula dois seis -> decimal { negative: "true" integer_part: "1" morphosyntactic_features: "," fractional_part: "26" }
            e.g. menos um ponto dois seis -> decimal { negative: "true" integer_part: "1" morphosyntactic_features: "." fractional_part: "26" }

        This decimal rule assumes that decimals can be pronounced as:
        (a cardinal) + ('vírgula' or 'ponto') plus (any sequence of cardinals <1000, including 'zero')

        Also writes large numbers in shortened form, e.g.
            e.g. um vírgula dois seis milhões -> decimal { negative: "false" integer_part: "1" morphosyntactic_features: "," fractional_part: "26" quantity: "milhões" }
            e.g. dois milhões -> decimal { negative: "false" integer_part: "2" quantity: "milhões" }
            e.g. mil oitcentos e vinte e quatro milhões -> decimal { negative: "false" integer_part: "1824" quantity: "milhões" }
    Args:
        cardinal: CardinalFst
        weight: the grammar's weight in a UnionFst's union

    """

    layout = [
        ["integer_part", "morphosyntactic_features", "fractional_part"],
        ["integer_part", "morphosyntactic_features", "fractional_part", "quantity"],
        ["integer_part", "quantity"],
        ["morphosyntactic_features", "fractional_part"],
        ["morphosyntactic_features", "fractional_part", "quantity"],
        ["negative", "integer_part", "morphosyntactic_features", "fractional_part"],
        ["negative", "integer_part", "morphosyntactic_features", "fractional_part", "quantity"],
        ["negative", "integer_part", "quantity"],
        ["negative", "morphosyntactic_features", "fractional_part"],
        ["negative", "morphosyntactic_features", "fractional_part", "quantity"],
    ]

    def __init__(self, cardinal: TokenFst, weight: float = 0):
        super().__init__(name="decimal", weight=weight)

        # number after decimal point can be any series of cardinals <1000, including 'zero'
        graph_decimal = cardinal.numbers_up_to_thousand
        graph_decimal = pynini.closure(graph_decimal + pynini.closure(delete_space)) + graph_decimal
        self.graph = graph_decimal

        # decimal point can be denoted by 'vírgula' or 'ponto'
        decimal_point = pynini.cross("vírgula", "morphosyntactic_features: \",\"")
        decimal_point |= pynini.cross("ponto", "morphosyntactic_features: \".\"")

        optional_graph_negative = pynini.closure(
            pynutil.insert("negative: ") + pynini.cross("menos", "\"true\"") + delete_extra_space, 0, 1
        )

        graph_fractional = pynutil.insert("fractional_part: \"") + graph_decimal + pynutil.insert("\"")

        cardinal_graph = cardinal.graph_no_exception | pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.pt.inverse_normalizer", "data/numbers/zero.tsv")
        )
        graph_integer = pynutil.insert("integer_part: \"") + cardinal_graph + pynutil.insert("\"")
        final_graph_wo_sign = (
            pynini.closure(graph_integer + delete_extra_space, 0, 1)
            + decimal_point
            + delete_extra_space
            + graph_fractional
        )
        final_graph = optional_graph_negative + final_graph_wo_sign

        self.final_graph_wo_negative = final_graph_wo_sign | get_quantity(
            final_graph_wo_sign, cardinal.numbers_up_to_million
        )
        final_graph |= optional_graph_negative + get_quantity(final_graph_wo_sign, cardinal.numbers_up_to_million)
        final_graph = self.add_tokens(final_graph)
        self.fst = final_graph.optimize()
