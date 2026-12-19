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
    delete_extra_space,
    delete_space,
    insert_space,
)
from nemo_text_processing.text_normalization.base import Date


class DateFst(Date):
    """
    Finite state transducer for verbalizing date, e.g.
        date { day: "1" month: "enero" preserve_order: true } -> 1 de enero
    """

    layout = [
        ["day", "month"],
        ["day", "month", "morphosyntactic_features"],
        ["day", "month", "morphosyntactic_features", "preserve_order"],
        ["day", "month", "morphosyntactic_features", "year"],
        ["day", "month", "morphosyntactic_features", "year", "preserve_order"],
        ["day", "month", "preserve_order"],
        ["day", "month", "year"],
        ["day", "month", "year", "preserve_order"],
    ]

    def __init__(self, weight: float = 0):
        super().__init__(name="date", weight=weight)
        month = (
            pynutil.delete("month:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )
        day = (
            pynutil.delete("day:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )
        year = (
            pynutil.delete("year:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )

        # day month
        graph_dmy = (
            day
            + delete_extra_space
            + pynutil.insert("de")
            + insert_space
            + month
            + (delete_extra_space + pynutil.insert("de") + insert_space + year).ques
        )
        graph_dmy |= (
            day
            + pynini.closure(delete_space)
            + pynutil.insert("/")
            + month
            + pynutil.delete(" morphosyntactic_features: \"/\"")
            + (pynini.closure(delete_space) + pynutil.insert("/") + year).ques
        )

        optional_preserve_order = pynini.closure(
            pynutil.delete("preserve_order:")
            + pynini.closure(delete_space)
            + pynutil.delete("true")
            + pynini.closure(delete_space)
            | pynutil.delete("field_order:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + NEMO_NOT_QUOTE
            + delete_double_quote
            + pynini.closure(delete_space)
        )

        final_graph = graph_dmy + pynini.closure(delete_space) + optional_preserve_order

        delete_tokens = self.delete_tokens(final_graph)
        self.fst = delete_tokens.optimize()
