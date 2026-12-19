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
    TokenFst,
    delete_double_quote,
    delete_field,
    delete_space,
)
from nemo_text_processing.text_normalization.base import Money


class MoneyFst(Money):
    """
    Finite state transducer for verbalizing money, e.g.
        money { integer_part: "تسعة" currency_maj: "يورو" preserve_order: true} -> "تسعة يورو"
        money { integer_part: "تسعة" currency_maj: "دولار" preserve_order: true} -> "تسعة دولار"
        money { currency_maj: "دولار" integer_part: "واحد" morphosyntactic_features: "currency_first"} -> "دولار واحد"
        money { integer_part: "خمسة" currency_maj: "دينار كويتي"} -> "خمسة دينار كويتي"

    Args:
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["currency_maj", "integer_part", "morphosyntactic_features"],
        ["fractional_part", "currency_min"],
        ["fractional_part", "currency_min", "preserve_order"],
        ["integer_part", "currency_maj"],
        ["integer_part", "currency_maj", "fractional_part"],
        ["integer_part", "currency_maj", "fractional_part", "currency_min"],
        ["integer_part", "currency_maj", "fractional_part", "currency_min", "preserve_order"],
        ["integer_part", "currency_maj", "fractional_part", "preserve_order"],
        ["integer_part", "currency_maj", "preserve_order"],
    ]

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="money", deterministic=deterministic, weight=weight)

        keep_space = pynini.accep(" ")

        maj = pynutil.delete("currency_maj: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        min = pynutil.delete("currency_min: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote

        fractional_part = (
            pynutil.delete("fractional_part: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        )

        integer_part = pynutil.delete("integer_part: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        add_and = pynutil.insert(" و")
        morph_currency_first = pynutil.delete(' morphosyntactic_features: "currency_first"')

        # currency_maj before integer_part; disambiguated via morphosyntactic_features for Sparrowhawk.
        graph_currency_first = maj + keep_space + integer_part + pynini.closure(delete_space) + morph_currency_first

        #  *** currency_maj + (***) (و) *** current_min
        graph_integer_with_minor = delete_field(
            integer_part
            + keep_space
            + maj
            + pynini.closure(delete_space)
            + add_and
            + fractional_part
            + pynini.closure(delete_space)
            + pynini.closure(keep_space + min, 0, 1),
            "preserve_order",
        )
        graph_integer_no_minor = delete_field(
            integer_part + keep_space + maj + pynini.closure(delete_space), "preserve_order"
        )
        graph_minor = delete_field(fractional_part + keep_space + pynini.closure(delete_space) + min, "preserve_order")

        graph = graph_currency_first | graph_integer_with_minor | graph_minor | graph_integer_no_minor

        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
