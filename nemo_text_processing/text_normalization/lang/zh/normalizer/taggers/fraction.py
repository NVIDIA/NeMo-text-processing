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

from nemo_text_processing.text_normalization.base.graph_utils import TokenFst, get_abs_path, insert_space
from nemo_text_processing.text_normalization.base import Fraction


class FractionFst(Fraction):
    """
    Finite state transducer for classifying fraction, e.g.,
        1/2 -> tokens { fraction { denominator: "二" numerator: "一"} }
        5又1/2 -> tokens { fraction { integer_part: "五" denominator: "二" numerator: "一" } }
        5又2分之1 -> tokens { {} }
        2分之1 -> tokens { fraction { denominator: "二" numerator: "一"} }
        100分之1 -> tokens { fraction { denominator: "一百" numerator: "一"} }
        百分之1 -> tokens { fraction { denominator: "百" numerator: "一"} }
        98% -> tokens { fraction { denominator: "百" numerator: "九十八"} }

    Args:
        cardinal: CardinalFst, decimal: DecimalFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        lm: whether to use for hybrid LM
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["denominator", "numerator"],
        ["integer_part", "denominator"],
        ["integer_part", "denominator", "numerator"],
        ["integer_part", "numerator", "denominator"],
        ["negative", "denominator", "numerator"],
        ["negative", "integer_part", "denominator"],
        ["negative", "integer_part", "denominator", "numerator"],
        ["negative", "integer_part", "numerator", "denominator"],
        ["negative", "numerator"],
        ["negative", "numerator", "denominator"],
        ["numerator"],
        ["numerator", "denominator"],
    ]

    def __init__(self, cardinal: TokenFst, deterministic: bool = True, lm: bool = False, weight: float = 0):
        super().__init__(name="fraction", deterministic=deterministic, weight=weight)

        graph_cardinals = cardinal.just_cardinals
        graph_digit = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.zh.normalizer", "data/number/digit.tsv")
        )
        graph_zero = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.zh.normalizer", "data/number/zero.tsv")
        )

        slash = pynutil.delete('/')
        morpheme = pynutil.delete('分之')
        suffix = pynini.union(
            "百",
            "千",
            "万",
            "十万",
            "百万",
            "千万",
            "亿",
            "十亿",
            "百亿",
            "千亿",
            "萬",
            "十萬",
            "百萬",
            "千萬",
            "億",
            "十億",
            "百億",
            "千億",
            "拾萬",
            "佰萬",
            "仟萬",
            "拾億",
            "佰億",
            "仟億",
            "拾万",
            "佰万",
            "仟万",
            "仟亿",
            "佰亿",
            "仟亿",
        )

        integer_component = pynutil.insert('integer_part: \"') + graph_cardinals + pynutil.insert("\"")
        denominator_component = pynutil.insert("denominator: \"") + graph_cardinals + pynutil.insert("\"")
        numerator_component = pynutil.insert("numerator: \"") + graph_cardinals + pynutil.insert("\"")

        graph_with_integer = (
            pynini.closure(integer_component + pynutil.delete('又'), 0, 1)
            + insert_space
            + numerator_component
            + slash
            + insert_space
            + denominator_component
        )  # 5又1/3

        graph_only_slash = numerator_component + slash + insert_space + denominator_component

        graph_morpheme = (denominator_component + morpheme + insert_space + numerator_component) | (
            integer_component
            + pynutil.delete('又')
            + insert_space
            + denominator_component
            + morpheme
            + insert_space
            + numerator_component
        )  # 5又3分之1

        graph_with_suffix = (
            pynini.closure(pynutil.insert("denominator: \"") + suffix + pynutil.insert("\""), 0, 1)
            + morpheme
            + insert_space
            + numerator_component
        )  # 万分之1

        percentage = pynutil.delete('%')

        graph_decimal = (
            pynutil.insert('integer_part: \"')
            + pynini.closure(
                graph_cardinals
                + pynutil.delete('.')
                + pynutil.insert('点')
                + pynini.closure((graph_digit | graph_zero), 1)
            )
            + pynutil.insert("\"")
        )
        graph_decimal_percentage = pynini.closure(
            graph_decimal + percentage + pynutil.insert(' denominator: \"百"'), 1
        )  # 5.6%

        graph_integer_percentage = pynini.closure(
            (numerator_component) + percentage + pynutil.insert(' denominator: \"百"'), 1
        )  # 5%

        graph_hundred = pynutil.delete('100%') + pynutil.insert('numerator: \"百\" denominator: \"百"')
        # 100%

        graph_optional_sign = (pynini.closure(pynutil.insert("negative: ") + pynini.cross("-", "\"负\""))) | (
            pynutil.insert('negative: ')
            + pynutil.insert("\"")
            + (pynini.accep('负') | pynini.cross('負', '负'))
            + pynutil.insert("\"")
        )

        graph = pynini.union(
            graph_with_integer,
            graph_only_slash,
            graph_morpheme,
            graph_with_suffix,
            graph_decimal_percentage,
            graph_integer_percentage,
            graph_hundred,
        )
        graph_with_sign = (
            (graph_optional_sign + insert_space + graph_with_integer)
            | (graph_optional_sign + insert_space + graph_only_slash)
            | (graph_optional_sign + insert_space + graph_morpheme)
            | (graph_optional_sign + insert_space + graph_with_suffix)
            | (graph_optional_sign + insert_space + graph_integer_percentage)
            | (graph_optional_sign + insert_space + graph_decimal_percentage)
            | (graph_optional_sign + insert_space + graph_hundred)
        )

        final_graph = graph | pynutil.add_weight(graph_with_sign, -3.0)

        self.just_fractions = graph.optimize()
        self.fractions = final_graph.optimize()

        final_graph = self.add_tokens(final_graph)
        self.fst = final_graph.optimize()
