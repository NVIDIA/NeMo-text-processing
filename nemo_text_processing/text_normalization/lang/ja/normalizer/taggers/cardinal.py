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
    NEMO_DIGIT_ARABIC,
    TokenFst,
    get_abs_path,
    insert_space,
    load_labels,
)
from nemo_text_processing.text_normalization.base import Cardinal


class CardinalFst(Cardinal):
    """
    Finite state transducer for classifying cardinals
        e.g. 23 -> cardinal { integer: "二十三" }
    """

    layout = [["integer"], ["negative", "integer"]]

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="cardinal", deterministic=deterministic, weight=weight)

        graph_zero = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.ja.normalizer", "data/numbers/zero.tsv")
        )
        graph_digit = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.ja.normalizer", "data/numbers/digit.tsv")
        )

        no_one = pynini.difference(NEMO_DIGIT_ARABIC, "1")
        no_zero_and_one = pynini.difference(no_one, "0")

        graph_digit_alt = no_zero_and_one @ graph_digit
        graph_ties = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.ja.normalizer", "data/numbers/ties.tsv")
        )
        graph_teen = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.ja.normalizer", "data/numbers/teen.tsv")
        )
        magnitudes = dict(
            load_labels(
                get_abs_path(
                    "nemo_text_processing.text_normalization.lang.ja.normalizer", "data/numbers/magnitude.tsv"
                )
            )
        )
        hundred = magnitudes["hundred"]
        thousand = magnitudes["thousand"]
        ten_thousand = magnitudes["ten_thousand"]
        hundred_million = magnitudes["hundred_million"]

        graph_all = (graph_ties + (graph_digit | pynutil.delete("0"))) | graph_teen | graph_digit

        hundreds = NEMO_DIGIT_ARABIC**3
        graph_hundred_component = (
            pynini.cross("1", hundred) | (graph_digit_alt + pynutil.insert(hundred))
        ) + pynini.union(
            pynini.closure(pynutil.delete("0")),
            (pynini.closure(pynutil.delete("0")) + graph_all),
        )
        graph_hundred = hundreds @ graph_hundred_component

        thousands = NEMO_DIGIT_ARABIC**4
        graph_thousand_component = (
            pynini.cross("1", thousand) | (graph_digit_alt + pynutil.insert(thousand))
        ) + pynini.union(
            pynini.closure(pynutil.delete("0")),
            graph_hundred_component,
            (pynini.closure(pynutil.delete("0")) + graph_all),
        )
        graph_thousand_component_alt = (graph_digit + pynutil.insert(thousand)) + pynini.union(
            pynini.closure(pynutil.delete("0")),
            graph_hundred_component,
            (pynini.closure(pynutil.delete("0")) + graph_all),
        )
        # this grammar is for larger number in later gramamr
        graph_thousand = thousands @ graph_thousand_component

        ten_thousands = NEMO_DIGIT_ARABIC**5
        graph_ten_thousand_component = (graph_digit + pynutil.insert(ten_thousand)) + pynini.union(
            pynini.closure(pynutil.delete("0")),
            graph_thousand_component,
            (pynutil.delete("0") + graph_hundred_component),
            (pynini.closure(pynutil.delete("0")) + graph_all),
        )
        graph_ten_thousand = ten_thousands @ graph_ten_thousand_component
        self.man = graph_ten_thousand.optimize()

        hundred_thousands = NEMO_DIGIT_ARABIC**6
        hundred_thousands_position = NEMO_DIGIT_ARABIC**2
        hundred_thousands_position = hundred_thousands_position @ graph_all
        graph_hundred_thousand_component = (hundred_thousands_position + pynutil.insert(ten_thousand)) + pynini.union(
            pynini.closure(pynutil.delete("0")),
            graph_thousand_component,
            (pynutil.delete("0") + graph_hundred_component),
            (pynini.closure(pynutil.delete("0")) + graph_all),
        )
        graph_hundred_thousand = hundred_thousands @ graph_hundred_thousand_component

        millions = NEMO_DIGIT_ARABIC**7
        million_position = NEMO_DIGIT_ARABIC**3
        million_position = million_position @ graph_hundred_component
        graph_million_component = (million_position + pynutil.insert(ten_thousand)) + pynini.union(
            pynini.closure(pynutil.delete("0")),
            graph_thousand_component,
            (pynutil.delete("0") + graph_hundred_component),
            (pynini.closure(pynutil.delete("0")) + graph_all),
        )
        graph_million = millions @ graph_million_component

        ten_millions = NEMO_DIGIT_ARABIC**8
        ten_million_position = NEMO_DIGIT_ARABIC**4
        ten_million_position = ten_million_position @ graph_thousand_component_alt
        graph_ten_million_component = (ten_million_position + pynutil.insert(ten_thousand)) + pynini.union(
            pynini.closure(pynutil.delete("0")),
            graph_thousand_component,
            (pynutil.delete("0") + graph_hundred_component),
            (pynini.closure(pynutil.delete("0")) + graph_all),
        )
        graph_ten_million = ten_millions @ graph_ten_million_component

        hundred_millions = NEMO_DIGIT_ARABIC**9
        graph_hundred_million_component = (graph_digit + pynutil.insert(hundred_million)) + pynini.union(
            pynini.closure(pynutil.delete("0")),
            graph_ten_million_component,
            (pynutil.delete("0") + graph_million_component),
            (pynutil.delete("00") + graph_hundred_thousand_component),
            (pynutil.delete("000") + graph_ten_thousand_component),
            (pynutil.delete("0000") + graph_thousand_component),
            ((pynutil.delete("00000") + graph_hundred_component)),
            (pynini.closure(pynutil.delete("0")) + graph_all),
        )
        graph_hundred_million = hundred_millions @ graph_hundred_million_component

        thousand_millions = NEMO_DIGIT_ARABIC**10
        thousand_millions_position = NEMO_DIGIT_ARABIC**2
        thousand_millions_position = thousand_millions_position @ graph_all
        graph_thousand_million_component = (
            thousand_millions_position + pynutil.insert(hundred_million)
        ) + pynini.union(
            pynini.closure(pynutil.delete("0")),
            graph_ten_million_component,
            (pynutil.delete("0") + graph_million_component),
            (pynutil.delete("00") + graph_hundred_thousand_component),
            (pynutil.delete("000") + graph_ten_thousand_component),
            (pynutil.delete("0000") + graph_thousand_component),
            ((pynutil.delete("00000") + graph_hundred_component)),
            (pynini.closure(pynutil.delete("0")) + graph_all),
        )
        graph_thousand_million = thousand_millions @ graph_thousand_million_component

        ten_billions = NEMO_DIGIT_ARABIC**11
        ten_billions_position = NEMO_DIGIT_ARABIC**3
        ten_billions_position = ten_billions_position @ graph_hundred_component
        graph_ten_billions_component = (ten_billions_position + pynutil.insert(hundred_million)) + pynini.union(
            pynini.closure(pynutil.delete("0")),
            graph_ten_million_component,
            (pynutil.delete("0") + graph_million_component),
            (pynutil.delete("00") + graph_hundred_thousand_component),
            (pynutil.delete("000") + graph_ten_thousand_component),
            (pynutil.delete("0000") + graph_thousand_component),
            ((pynutil.delete("00000") + graph_hundred_component)),
            (pynini.closure(pynutil.delete("0")) + graph_all),
        )
        graph_ten_billions = ten_billions @ graph_ten_billions_component

        hundred_billions = NEMO_DIGIT_ARABIC**12
        hundred_billions_position = NEMO_DIGIT_ARABIC**4
        hundred_billions_position = hundred_billions_position @ graph_thousand_component_alt
        graph_hundred_billions_component = (
            hundred_billions_position + pynutil.insert(hundred_million)
        ) + pynini.union(
            pynini.closure(pynutil.delete("0")),
            graph_ten_million_component,
            (pynutil.delete("0") + graph_million_component),
            (pynutil.delete("00") + graph_hundred_thousand_component),
            (pynutil.delete("000") + graph_ten_thousand_component),
            (pynutil.delete("0000") + graph_thousand_component),
            ((pynutil.delete("00000") + graph_hundred_component)),
            (pynini.closure(pynutil.delete("0")) + graph_all),
        )
        graph_hundred_billions = hundred_billions @ graph_hundred_billions_component

        graph = pynini.union(
            graph_hundred_billions,
            graph_ten_billions,
            graph_thousand_million,
            graph_hundred_million,
            graph_ten_million,
            graph_million,
            graph_hundred_thousand,
            graph_ten_thousand,
            graph_thousand,
            graph_hundred,
            graph_all,
            graph_zero,
        )
        self.just_cardinals = graph.optimize()

        optional_sign = (
            pynutil.insert('negative: "')
            + pynini.string_file(
                get_abs_path("nemo_text_processing.text_normalization.lang.ja.normalizer", "data/numbers/sign.tsv")
            )
            + pynutil.insert('"')
        )

        final_graph = (optional_sign + insert_space + pynutil.insert('integer: "') + graph + pynutil.insert('"')) | (
            pynutil.insert('integer: "') + graph + pynutil.insert('"')
        )

        final_graph = self.add_tokens(final_graph)

        self.fst = final_graph.optimize()
