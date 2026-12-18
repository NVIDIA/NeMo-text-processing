# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from nemo_text_processing.inverse_text_normalization.te.graph_utils import (
    NEMO_NOT_QUOTE,
    NEMO_TE_ZERO,
    GraphFst,
    delete_space,
)


class MoneyFst(GraphFst):
    """
    Finite state transducer for verbalizing Telugu money.

    Examples:
        money { integer_part: "౧౦" currency_maj: "₹" }
        -> ₹౧౦

        money { integer_part: "౧౦" currency_maj: "₹"
                fractional_part: "౫౦" currency_min: "₹" }
        -> ₹౧౦.౫౦
    """

    def __init__(self):
        super().__init__(name="money", kind="verbalize")

        quoted_value = pynutil.delete('"') + pynini.closure(NEMO_NOT_QUOTE, 1) + pynutil.delete('"')

        major_currency = pynutil.delete("currency_maj:") + delete_space + quoted_value

        minor_currency = pynutil.delete("currency_min:") + delete_space + quoted_value

        minor_currency_delete = (
            pynutil.delete("currency_min:")
            + delete_space
            + pynutil.delete('"')
            + pynini.closure(pynutil.delete(NEMO_NOT_QUOTE), 1)
            + pynutil.delete('"')
        )

        integer = pynutil.delete("integer_part:") + delete_space + quoted_value

        fractional = pynutil.delete("fractional_part:") + delete_space + quoted_value

        major_only = major_currency + delete_space + integer

        major_and_minor = (
            major_currency
            + delete_space
            + integer
            + pynutil.insert(".")
            + delete_space
            + fractional
            + delete_space
            + minor_currency_delete
        )

        minor_only = minor_currency + delete_space + NEMO_TE_ZERO + pynutil.insert(".") + fractional

        graph = pynini.union(
            major_and_minor,
            major_only,
            minor_only,
        )

        self.fst = self.delete_tokens(graph).optimize()
