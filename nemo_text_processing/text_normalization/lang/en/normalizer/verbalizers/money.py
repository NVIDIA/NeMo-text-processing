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

from nemo_text_processing.text_normalization.base import Money
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_NOT_QUOTE,
    TokenFst,
    delete_double_quote,
    delete_extra_space,
    delete_field,
    get_abs_path,
    insert_space,
)

per_units = pynini.string_file(
    get_abs_path("nemo_text_processing.text_normalization.lang.en.normalizer", "data/money/per_unit.tsv")
)


class MoneyFst(Money):
    """
    Finite state transducer for verbalizing money, e.g.
        money { integer_part: "twelve" fractional_part: "o five" currency: "dollars" } -> twelve o five dollars

    Args:
        decimal: DecimalFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["fractional_part", "currency_maj"],
        ["fractional_part", "currency_maj", "morphosyntactic_features"],
        ["fractional_part", "currency_min"],
        ["fractional_part", "currency_min", "morphosyntactic_features"],
        ["fractional_part", "currency_min", "preserve_order"],
        ["fractional_part", "currency_min", "preserve_order", "morphosyntactic_features"],
        ["fractional_part", "quantity", "currency_maj"],
        ["fractional_part", "quantity", "currency_maj", "morphosyntactic_features"],
        ["integer_part", "currency_maj"],
        ["integer_part", "currency_maj", "fractional_part", "currency_min"],
        ["integer_part", "currency_maj", "fractional_part", "currency_min", "morphosyntactic_features"],
        ["integer_part", "currency_maj", "fractional_part", "currency_min", "preserve_order"],
        [
            "integer_part",
            "currency_maj",
            "fractional_part",
            "currency_min",
            "preserve_order",
            "morphosyntactic_features",
        ],
        ["integer_part", "currency_maj", "morphosyntactic_features"],
        ["integer_part", "fractional_part", "currency_maj"],
        ["integer_part", "fractional_part", "currency_maj", "morphosyntactic_features"],
        ["integer_part", "fractional_part", "quantity", "currency_maj"],
        ["integer_part", "fractional_part", "quantity", "currency_maj", "morphosyntactic_features"],
        ["integer_part", "quantity", "currency_maj"],
        ["integer_part", "quantity", "currency_maj", "morphosyntactic_features"],
        ["negative", "fractional_part", "currency_maj"],
        ["negative", "fractional_part", "currency_maj", "morphosyntactic_features"],
        ["negative", "fractional_part", "quantity", "currency_maj"],
        ["negative", "fractional_part", "quantity", "currency_maj", "morphosyntactic_features"],
        ["negative", "integer_part", "currency_maj"],
        ["negative", "integer_part", "currency_maj", "morphosyntactic_features"],
        ["negative", "integer_part", "fractional_part", "currency_maj"],
        ["negative", "integer_part", "fractional_part", "currency_maj", "morphosyntactic_features"],
        ["negative", "integer_part", "fractional_part", "quantity", "currency_maj"],
        ["negative", "integer_part", "fractional_part", "quantity", "currency_maj", "morphosyntactic_features"],
        ["negative", "integer_part", "quantity", "currency_maj"],
        ["negative", "integer_part", "quantity", "currency_maj", "morphosyntactic_features"],
    ]

    def __init__(self, decimal: TokenFst, deterministic: bool = True, weight: float = 0):
        super().__init__(name="money", deterministic=deterministic, weight=weight)
        keep_space = pynini.accep(" ")
        maj = pynutil.delete('currency_maj: "') + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        min = pynutil.delete('currency_min: "') + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote

        fractional_part = (
            pynutil.delete('fractional_part: "') + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        )

        integer_part = decimal.integer

        #  *** currency_maj
        graph_integer = integer_part + keep_space + maj

        #  *** currency_maj + (***) | ((and) *** current_min)
        fractional = fractional_part + delete_extra_space + min

        if not deterministic:
            fractional |= pynutil.insert("and ") + fractional

        graph_integer_with_minor = delete_field(
            integer_part + keep_space + maj + keep_space + fractional, "preserve_order"
        )

        # *** point *** currency_maj
        graph_decimal = decimal.numbers + keep_space + maj

        # *** current_min
        graph_minor = delete_field(fractional_part + delete_extra_space + min, "preserve_order")

        graph = graph_integer | graph_integer_with_minor | graph_decimal | graph_minor

        if not deterministic:
            graph |= delete_field(graph_integer, "preserve_order")

        per_units_normalized = pynini.project(per_units, "output")
        remove_per_units_normalized = (
            pynutil.delete(' morphosyntactic_features: "') + insert_space + per_units_normalized + pynutil.delete('" ')
        )
        graph += remove_per_units_normalized.ques

        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
