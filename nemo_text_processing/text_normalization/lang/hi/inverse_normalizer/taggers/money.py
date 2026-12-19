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

from nemo_text_processing.text_normalization.base import Money
from nemo_text_processing.text_normalization.base.graph_utils import (
    TokenFst,
    convert_space,
    delete_extra_space,
    delete_space,
    get_abs_path,
    insert_space,
)


class MoneyFst(Money):
    """
    Finite state transducer for classifying measure
        e.g. बहत्तर लाइटकॉइन -> money { integer_part: "७२" currency: "ł" }
        e.g. बहत्तर मोनेरो -> money { integer_part: "७२" currency: "ɱ" }

    Args:
        cardinal: CardinalFst
        decimal: DecimalFst
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["fractional_part", "currency"],
        ["fractional_part", "quantity", "currency"],
        ["integer_part", "currency"],
        ["integer_part", "currency", "fractional_part"],
        ["integer_part", "fractional_part", "currency"],
        ["integer_part", "fractional_part", "quantity", "currency"],
    ]

    def __init__(self, cardinal: TokenFst, decimal: TokenFst, weight: float = 0):
        super().__init__(name="money", weight=weight)

        cardinal_graph = cardinal.graph_no_exception
        cardinal_single_and_double_digit_graph = cardinal.graph_digit | cardinal.graph_teens_and_ties
        decimal_graph = decimal.final_graph_wo_negative
        currency_graph = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.hi.inverse_normalizer", "data/money/currency.tsv"
            )
        ).invert()
        paune_graph = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.hi.inverse_normalizer", "data/numbers/paune.tsv"
            )
        ).invert()

        self.integer = pynutil.insert("integer_part: \"") + cardinal_graph + pynutil.insert("\"")
        self.integer_quarterly_measures = pynutil.insert("integer_part: \"") + cardinal_single_and_double_digit_graph
        self.integer_paune = pynutil.insert("integer_part: \"") + paune_graph
        self.paise = pynutil.insert("fractional_part: \"") + cardinal_graph + pynutil.insert("\"")
        self.fraction = decimal_graph
        self.currency = pynutil.insert("currency: \"") + currency_graph + pynutil.insert("\" ")
        aur = pynutil.delete("और")
        delete_hundred = pynutil.delete("सौ")
        delete_lakh = pynutil.delete("लाख")
        delete_hazar = pynutil.delete("हजार") | pynutil.delete("हज़ार")
        delete_crore = pynutil.delete("करोड़") | pynutil.delete("करोड़")

        graph_currency_decimal = self.fraction + delete_extra_space + self.currency
        graph_currency_cardinal = self.integer + delete_extra_space + self.currency

        graph_rupay_and_paisa = (
            graph_currency_cardinal
            + delete_extra_space
            + pynini.closure(aur + delete_extra_space, 0, 1)
            + self.paise
            + delete_extra_space
            + pynutil.delete(currency_graph)
        )
        # cases for saade,sava with teens and ties
        graph_saade_teens_ties = (
            pynutil.delete("साढ़े")
            + pynini.closure(delete_space)
            + self.integer_quarterly_measures
            + pynutil.insert("\"")
            + pynini.closure(delete_space)
            + pynutil.insert(" fractional_part: \"५०\"")
            + delete_extra_space
            + self.currency
        )
        graph_sava_teens_ties = (
            pynutil.delete("सवा")
            + pynini.closure(delete_space)
            + self.integer_quarterly_measures
            + pynutil.insert("\"")
            + pynini.closure(delete_space)
            + pynutil.insert(" fractional_part: \"२५\"")
            + delete_extra_space
            + self.currency
        )
        graph_dedh = (
            pynini.union(pynutil.delete("डेढ़") | pynutil.delete("डेढ़"))
            + pynini.closure(delete_space)
            + pynutil.insert("integer_part: \"१\"")
            + pynini.closure(delete_space)
            + pynutil.insert(" fractional_part: \"५०\"")
            + delete_extra_space
            + self.currency
        )
        graph_dhaai = (
            pynutil.delete("ढाई")
            + pynini.closure(delete_space)
            + pynutil.insert("integer_part: \"२\"")
            + pynini.closure(delete_space)
            + pynutil.insert(" fractional_part: \"५०\"")
            + delete_extra_space
            + self.currency
        )

        graph_exceptions_teens_ties = graph_saade_teens_ties | graph_sava_teens_ties | graph_dedh | graph_dhaai

        # cases for saade,sava,paune,dedh and dhaai with hundreds and thousands
        graph_exceptions = self.integer + delete_extra_space + self.currency

        # exceptions with lakhs
        graph_saade_lakh = pynutil.add_weight(
            pynutil.delete("साढ़े")
            + pynini.closure(delete_space)
            + self.integer_quarterly_measures
            + pynini.closure(delete_space)
            + pynutil.insert("५००००", weight=-0.1)
            + pynutil.insert("\"")
            + pynini.closure(delete_space)
            + delete_lakh
            + delete_extra_space
            + self.currency,
            0.01,
        )
        graph_sava_lakh = pynutil.add_weight(
            pynutil.delete("सवा")
            + pynini.closure(delete_space)
            + self.integer_quarterly_measures
            + pynini.closure(delete_space)
            + pynutil.insert("२५०००", weight=-0.1)
            + pynutil.insert("\"")
            + pynini.closure(delete_space)
            + delete_lakh
            + delete_extra_space
            + self.currency,
            0.01,
        )
        graph_paune_lakh = (
            pynutil.delete("पौने")
            + pynini.closure(delete_space)
            + self.integer_paune
            + pynini.closure(delete_space)
            + pynutil.insert("७५०००", weight=-0.1)
            + pynutil.insert("\"")
            + pynini.closure(delete_space)
            + delete_lakh
            + delete_extra_space
            + self.currency
        )
        graph_dedh_lakh = (
            pynini.union(pynutil.delete("डेढ़") | pynutil.delete("डेढ़"))
            + pynini.closure(delete_space)
            + pynutil.insert("integer_part: \"")
            + pynutil.insert("१५००००", weight=-0.1)
            + pynutil.insert("\"")
            + pynini.closure(delete_space)
            + delete_lakh
            + delete_extra_space
            + self.currency
        )
        graph_dhaai_lakh = (
            pynutil.delete("ढाई")
            + pynini.closure(delete_space)
            + pynutil.insert("integer_part: \"")
            + pynutil.insert("२५००००", weight=-0.1)
            + pynutil.insert("\"")
            + pynini.closure(delete_space)
            + delete_lakh
            + delete_extra_space
            + self.currency
        )

        graph_exceptions_lakhs = (
            graph_saade_lakh | graph_sava_lakh | graph_paune_lakh | graph_dedh_lakh | graph_dhaai_lakh
        )

        # exceptions with crores
        graph_saade_crore = (
            pynutil.delete("साढ़े")
            + pynini.closure(delete_space)
            + self.integer_quarterly_measures
            + pynini.closure(delete_space)
            + pynutil.insert("५००००००", weight=-0.1)
            + pynutil.insert("\"")
            + pynini.closure(delete_space)
            + delete_crore
            + delete_extra_space
            + self.currency
        )
        graph_sava_crore = (
            pynutil.delete("सवा")
            + pynini.closure(delete_space)
            + self.integer_quarterly_measures
            + pynini.closure(delete_space)
            + pynutil.insert("२५०००००", weight=-0.1)
            + pynutil.insert("\"")
            + pynini.closure(delete_space)
            + delete_crore
            + delete_extra_space
            + self.currency
        )
        graph_paune_crore = (
            pynutil.delete("पौने")
            + pynini.closure(delete_space)
            + self.integer_paune
            + pynini.closure(delete_space)
            + pynutil.insert("७५०००००", weight=-0.1)
            + pynutil.insert("\"")
            + pynini.closure(delete_space)
            + delete_crore
            + delete_extra_space
            + self.currency
        )
        graph_dhaai_crore = (
            pynutil.delete("ढाई")
            + pynini.closure(delete_space)
            + pynutil.insert("integer_part: \"")
            + pynutil.insert("२५००००००", weight=-0.1)
            + pynutil.insert("\"")
            + pynini.closure(delete_space)
            + delete_crore
            + delete_extra_space
            + self.currency
        )
        graph_dedh_crore = (
            pynini.union(pynutil.delete("डेढ़") | pynutil.delete("डेढ़"))
            + pynini.closure(delete_space)
            + pynutil.insert("integer_part: \"")
            + pynutil.insert("१५००००००", weight=-0.1)
            + pynutil.insert("\"")
            + pynini.closure(delete_space)
            + delete_crore
            + delete_extra_space
            + self.currency
        )

        graph_exceptions_crores = (
            graph_saade_crore | graph_sava_crore | graph_paune_crore | graph_dedh_crore | graph_dhaai_crore
        )

        graph_quarterly_measures = (
            graph_exceptions_teens_ties | graph_exceptions | graph_exceptions_lakhs | graph_exceptions_crores
        )

        graph = graph_currency_decimal | graph_currency_cardinal | graph_rupay_and_paisa | graph_quarterly_measures
        self.graph = graph.optimize()

        final_graph = self.add_tokens(graph)
        self.fst = final_graph
