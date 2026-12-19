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

from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_NOT_QUOTE,
    NEMO_SIGMA,
    NEMO_SPACE,
    TokenFst,
    delete_double_quote,
    delete_field,
    get_abs_path,
)
from nemo_text_processing.text_normalization.lang.es.graph_utils import shift_cardinal_gender, strip_cardinal_apocope
from nemo_text_processing.text_normalization.base import Money

fem = pynini.string_file(
    (get_abs_path("nemo_text_processing.text_normalization.lang.es.normalizer", "data/money/currency_plural_fem.tsv"))
)
masc = pynini.string_file(
    (get_abs_path("nemo_text_processing.text_normalization.lang.es.normalizer", "data/money/currency_plural_masc.tsv"))
)

fem_singular = pynini.project(fem, "input")
masc_singular = pynini.project(masc, "input")

fem_plural = pynini.project(fem, "output")
masc_plural = pynini.project(masc, "output")


class MoneyFst(Money):
    """
    Finite state transducer for verbalizing money, e.g.
        money { currency_maj: "euro" integer_part: "un"} -> "un euro"
        money { currency_maj: "euro" integer_part: "un" fractional_part: "cero cero un"} -> "uno coma cero cero uno euros"
        money { integer_part: "un" currency_maj: "libra" fractional_part: "cuarenta" preserve_order: true} -> "una libra cuarenta"
        money { integer_part: "un" currency_maj: "libra" fractional_part: "cuarenta" currency_min: "peniques" preserve_order: true} -> "una libra con cuarenta peniques"
        money { fractional_part: "un" currency_min: "penique" preserve_order: true} -> "un penique"

    Args:
        decimal: TokenFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["fractional_part", "currency_min"],
        ["fractional_part", "currency_min", "preserve_order"],
        ["integer_part", "currency_maj"],
        ["integer_part", "currency_maj", "fractional_part"],
        ["integer_part", "currency_maj", "fractional_part", "currency_min"],
        ["integer_part", "currency_maj", "fractional_part", "currency_min", "preserve_order"],
        ["integer_part", "currency_maj", "fractional_part", "preserve_order"],
        ["integer_part", "fractional_part", "currency_maj"],
        ["integer_part", "fractional_part", "preserve_order", "currency_maj"],
        ["integer_part", "fractional_part", "quantity", "currency_maj"],
        ["integer_part", "fractional_part", "quantity", "preserve_order", "currency_maj"],
        ["integer_part", "quantity", "currency_maj"],
        ["integer_part", "quantity", "preserve_order", "currency_maj"],
        ["negative", "integer_part", "fractional_part", "currency_maj"],
        ["negative", "integer_part", "fractional_part", "preserve_order", "currency_maj"],
        ["negative", "integer_part", "fractional_part", "quantity", "currency_maj"],
        ["negative", "integer_part", "fractional_part", "quantity", "preserve_order", "currency_maj"],
        ["negative", "integer_part", "quantity", "currency_maj"],
        ["negative", "integer_part", "quantity", "preserve_order", "currency_maj"],
    ]

    def __init__(self, decimal: TokenFst, deterministic: bool = True, weight: float = 0):
        super().__init__(name="money", deterministic=deterministic, weight=weight)

        maj_singular_masc = (
            pynutil.delete("currency_maj: \"")
            + (pynini.closure(NEMO_NOT_QUOTE, 1) @ masc_singular)
            + delete_double_quote
        )
        maj_singular_fem = (
            pynutil.delete("currency_maj: \"")
            + (pynini.closure(NEMO_NOT_QUOTE, 1) @ fem_singular)
            + delete_double_quote
        )

        maj_plural_masc = (
            pynutil.delete("currency_maj: \"")
            + (pynini.closure(NEMO_NOT_QUOTE, 1) @ masc_plural)
            + delete_double_quote
        )
        maj_plural_fem = (
            pynutil.delete("currency_maj: \"") + (pynini.closure(NEMO_NOT_QUOTE, 1) @ fem_plural) + delete_double_quote
        )

        maj_masc = maj_plural_masc | maj_singular_masc  # Tagger kept quantity resolution stable
        maj_fem = maj_plural_fem | maj_singular_fem

        min_singular_masc = (
            pynutil.delete("currency_min: \"")
            + (pynini.closure(NEMO_NOT_QUOTE, 1) @ masc_singular)
            + delete_double_quote
        )
        min_singular_fem = (
            pynutil.delete("currency_min: \"")
            + (pynini.closure(NEMO_NOT_QUOTE, 1) @ fem_singular)
            + delete_double_quote
        )

        min_plural_masc = (
            pynutil.delete("currency_min: \"")
            + (pynini.closure(NEMO_NOT_QUOTE, 1) @ masc_plural)
            + delete_double_quote
        )
        min_plural_fem = (
            pynutil.delete("currency_min: \"") + (pynini.closure(NEMO_NOT_QUOTE, 1) @ fem_plural) + delete_double_quote
        )

        min_masc = min_plural_masc | min_singular_masc
        min_fem = min_plural_fem | min_singular_fem

        fractional_part = (
            pynutil.delete("fractional_part: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        )

        integer_part = pynutil.delete("integer_part: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        optional_add_and = pynini.closure(pynutil.insert(pynini.union("con ", "y ")), 0, 1)

        #  *** currency_maj
        graph_integer_masc = integer_part + NEMO_SPACE + maj_masc
        graph_integer_fem = shift_cardinal_gender(integer_part) + NEMO_SPACE + maj_fem

        graph_integer = graph_integer_fem | graph_integer_masc

        #  *** currency_maj + (***) | ((con) *** current_min)
        graph_integer_with_minor_masc = delete_field(
            graph_integer_masc
            + NEMO_SPACE
            + pynini.union(
                optional_add_and + strip_cardinal_apocope(fractional_part),
                (optional_add_and + fractional_part + NEMO_SPACE + min_masc),
                (optional_add_and + shift_cardinal_gender(fractional_part) + NEMO_SPACE + min_fem),
            ),
            "preserve_order",
        )

        graph_integer_with_minor_fem = delete_field(
            graph_integer_fem
            + NEMO_SPACE
            + pynini.union(
                optional_add_and + shift_cardinal_gender(fractional_part),
                (optional_add_and + fractional_part + NEMO_SPACE + min_masc),
                (optional_add_and + shift_cardinal_gender(fractional_part) + NEMO_SPACE + min_fem),
            ),
            "preserve_order",
        )

        graph_integer_with_minor = graph_integer_with_minor_fem | graph_integer_with_minor_masc

        ## *** coma *** currency_maj
        graph_decimal_masc = decimal.graph_masc + NEMO_SPACE + maj_masc

        graph_decimal_fem = decimal.graph_fem
        graph_decimal_fem |= decimal.numbers_only_quantity  # can still have "x billions" with fem currency
        graph_decimal_fem += NEMO_SPACE + maj_fem

        graph_decimal = graph_decimal_fem | graph_decimal_masc
        graph_decimal = (
            pynini.cdrewrite(
                pynutil.insert(" de"), "quantity: \"" + pynini.closure(NEMO_NOT_QUOTE, 1), "\"", NEMO_SIGMA
            )
            @ graph_decimal
        )  # formally it's millones/billones de ***

        # *** current_min
        graph_minor_masc = delete_field(fractional_part + NEMO_SPACE + min_masc, "preserve_order")
        graph_minor_fem = delete_field(shift_cardinal_gender(fractional_part) + NEMO_SPACE + min_fem, "preserve_order")

        graph_minor = graph_minor_fem | graph_minor_masc

        graph = graph_integer | graph_integer_with_minor | graph_decimal | graph_minor

        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
