# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# Copyright 2024 and onwards Google, Inc.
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

from nemo_text_processing.text_normalization.base import Fraction
from nemo_text_processing.text_normalization.base.graph_utils import (
    INPUT_CASED,
    INPUT_LOWER_CASED,
    MIN_NEG_WEIGHT,
    NEMO_SIGMA,
    TO_LOWER,
    TokenFst,
    capitalized_input_graph,
    delete_extra_space,
    delete_space,
    get_abs_path,
    load_labels,
)
from nemo_text_processing.text_normalization.lang.hi.graph_utils import NEMO_DIGIT_DEVANAGARI


class FractionFst(Fraction):
    """
    Finite state transducer for classifying fraction
        Fraction "/" is determined by "बटा"
            e.g. ऋण एक बटा छब्बीस -> fraction { negative: "true" numerator: "१" denominator: "२६" }
            e.g. छह सौ साठ बटा पाँच सौ तैंतालीस -> fraction { negative: "false" numerator: "६६०" denominator: "५४३" }


        The fractional rule assumes that fractions can be pronounced as:
        (a cardinal) + ('बटा') plus (a cardinal, excluding 'शून्य')
    Args:
        cardinal: CardinalFst
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["integer_part", "numerator", "denominator"],
        ["negative", "integer_part", "numerator", "denominator"],
        ["negative", "numerator", "denominator"],
        ["numerator", "denominator"],
    ]

    def __init__(self, cardinal: TokenFst, weight: float = 0):
        super().__init__(name="fraction", weight=weight)
        # integer_part # numerator # denominator
        graph_cardinal = cardinal.graph_no_exception

        integer = pynutil.insert("integer_part: \"") + graph_cardinal + pynutil.insert("\" ")
        integer += pynini.closure(delete_space)
        delete_bata = pynini.union(pynutil.delete(" बटा ") | pynutil.delete(" बटे "))

        numerator = pynutil.insert("numerator: \"") + graph_cardinal + pynutil.insert("\"")
        denominator = pynutil.insert(" denominator: \"") + graph_cardinal + pynutil.insert("\"")

        graph_fraction = numerator + delete_bata + denominator
        graph_mixed_fraction = (
            integer + delete_extra_space + pynutil.delete("सही") + pynini.closure(delete_space) + graph_fraction
        )

        graph_saade = pynutil.add_weight(
            pynutil.delete("साढ़े")
            + pynini.closure(delete_space)
            + integer
            + pynutil.insert("numerator: \"१\"")
            + pynini.closure(delete_space)
            + pynutil.insert(" denominator: \"२\""),
            -0.01,
        )
        graph_sava = pynutil.add_weight(
            pynutil.delete("सवा")
            + pynini.closure(delete_space)
            + integer
            + pynutil.insert("numerator: \"१\"")
            + pynini.closure(delete_space)
            + pynutil.insert(" denominator: \"४\""),
            -0.001,
        )
        graph_paune = pynutil.add_weight(
            pynutil.delete("पौने")
            + pynini.closure(delete_space)
            + integer
            + pynutil.insert("numerator: \"३\"")
            + pynini.closure(delete_space)
            + pynutil.insert(" denominator: \"४\""),
            -0.01,
        )
        graph_dedh = pynutil.add_weight(
            pynini.union(pynutil.delete("डेढ़") | pynutil.delete("डेढ़"))
            + pynini.closure(delete_space)
            + pynutil.insert("integer_part: \"१\"")
            + pynutil.insert(" numerator: \"१\"")
            + pynini.closure(delete_space)
            + pynutil.insert(" denominator: \"२\""),
            -0.01,
        )
        graph_dhaai = pynutil.add_weight(
            pynutil.delete("ढाई")
            + pynini.closure(delete_space)
            + pynutil.insert("integer_part: \"२\"")
            + pynutil.insert(" numerator: \"१\"")
            + pynini.closure(delete_space)
            + pynutil.insert(" denominator: \"२\""),
            -0.1,
        )

        graph_aadha_and_saade_only = (
            pynini.union(pynutil.delete("आधा") | pynutil.delete("साढ़े"))
            + pynini.closure(delete_space)
            + pynutil.insert(" numerator: \"१\"")
            + pynini.closure(delete_space)
            + pynutil.insert(" denominator: \"२\"")
        )
        graph_sava_only = (
            pynutil.delete("सवा")
            + pynini.closure(delete_space)
            + pynutil.insert(" numerator: \"१\"")
            + pynini.closure(delete_space)
            + pynutil.insert(" denominator: \"४\"")
        )
        graph_paune_only = (
            pynini.union(pynutil.delete("पौन") | pynutil.delete("पौना"))
            + pynini.closure(delete_space)
            + pynutil.insert("numerator: \"३\"")
            + pynini.closure(delete_space)
            + pynutil.insert(" denominator: \"४\"")
        )

        graph_tihaai = (
            numerator
            + pynini.closure(delete_space)
            + pynutil.delete("तिहाई")
            + pynini.closure(delete_space)
            + pynutil.insert(" denominator: \"३\"")
        )
        graph_chauthaai = (
            numerator
            + pynini.closure(delete_space)
            + pynutil.delete("चौथाई")
            + pynini.closure(delete_space)
            + pynutil.insert(" denominator: \"४\"")
        )

        graph_quarterly_exceptions = (
            graph_saade
            | graph_sava
            | graph_paune
            | graph_dedh
            | graph_dhaai
            | graph_aadha_and_saade_only
            | graph_sava_only
            | graph_paune_only
            | graph_tihaai
            | graph_chauthaai
        )

        graph = graph_fraction | graph_mixed_fraction | graph_quarterly_exceptions
        self.graph = graph.optimize()
        self.final_graph_wo_negative = graph
        optional_graph_negative = pynini.closure(
            pynutil.insert("negative: ") + pynini.cross("ऋण", "\"true\"") + delete_extra_space,
            0,
            1,
        )
        graph = optional_graph_negative + graph
        final_graph = self.add_tokens(graph)
        self.fst = final_graph.optimize()
