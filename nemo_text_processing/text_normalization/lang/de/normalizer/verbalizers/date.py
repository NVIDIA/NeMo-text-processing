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
    TokenFst,
    delete_double_quote,
    delete_field,
    get_abs_path,
    load_labels,
)
from nemo_text_processing.text_normalization.base import Date


class DateFst(Date):
    """
    Finite state transducer for verbalizing date, e.g.
        date { day: "vier" month: "april" year: "zwei tausend zwei" } -> "vierter april zwei tausend zwei"
        date { day: "vier" month: "mai" year: "zwei tausend zwei" } -> "vierter mai zwei tausend zwei"

    Args:
        ordinal: ordinal verbalizer TokenFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["day", "month"],
        ["day", "month", "field_order"],
        ["day", "month", "field_order", "preserve_order"],
        ["day", "month", "preserve_order"],
        ["day", "month", "preserve_order", "field_order"],
        ["day", "month", "year"],
        ["day", "month", "year", "field_order"],
        ["day", "month", "year", "field_order", "preserve_order"],
        ["day", "month", "year", "preserve_order"],
        ["day", "month", "year", "preserve_order", "field_order"],
        ["month", "year"],
        ["month", "year", "field_order"],
        ["month", "year", "field_order", "preserve_order"],
        ["month", "year", "preserve_order"],
        ["month", "year", "preserve_order", "field_order"],
        ["year"],
        ["year", "field_order"],
        ["year", "field_order", "preserve_order"],
        ["year", "preserve_order"],
        ["year", "preserve_order", "field_order"],
    ]

    def __init__(self, ordinal: TokenFst, deterministic: bool = True, weight: float = 0):
        super().__init__(name="date", deterministic=deterministic, weight=weight)

        day_cardinal = pynutil.delete("day: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        day = day_cardinal @ pynini.cdrewrite(ordinal.ordinal_stem, "", "[EOS]", NEMO_SIGMA) + pynutil.insert("ter")

        months_names = pynini.union(
            *[
                x[1]
                for x in load_labels(
                    get_abs_path(
                        "nemo_text_processing.text_normalization.lang.de.normalizer", "data/months/abbr_to_name.tsv"
                    )
                )
            ]
        )
        month = pynutil.delete("month: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        final_month = month @ months_names
        final_month |= month @ pynini.difference(NEMO_SIGMA, months_names) @ pynini.cdrewrite(
            ordinal.ordinal_stem, "", "[EOS]", NEMO_SIGMA
        ) + pynutil.insert("ter")

        year = pynutil.delete("year: \"") + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote

        # day month year
        graph_dmy = day + pynini.accep(" ") + final_month + pynini.closure(pynini.accep(" ") + year, 0, 1)
        graph_dmy |= final_month + pynini.accep(" ") + year

        self.graph = graph_dmy | year
        final_graph = delete_field(self.graph, "preserve_order")

        delete_tokens = self.delete_tokens(final_graph)
        self.fst = delete_tokens.optimize()
