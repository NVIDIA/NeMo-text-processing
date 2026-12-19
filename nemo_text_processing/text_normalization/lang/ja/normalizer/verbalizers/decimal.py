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
    NEMO_NOT_QUOTE,
    TokenFst,
    delete_double_quote,
    delete_space,
    get_abs_path,
    load_labels,
)
from nemo_text_processing.text_normalization.base import Decimal


class DecimalFst(Decimal):
    """
    Finite state transducer for verbalizing decimal, e.g.
        decimal { integer_part: "零" fractional_part: "五" } -> 零点五
        decimal { positive: "-" integer_part: "零" fractional_part: "五" } -> マイナス零点五
    """

    layout = [["integer_part", "fractional_part"], ["negative", "integer_part", "fractional_part"]]

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="decimal", deterministic=deterministic, weight=weight)

        decimal_point = load_labels(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.ja.normalizer", "data/numbers/decimal_point.tsv"
            )
        )[0][1]

        graph_integer = pynutil.delete('integer_part: "') + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote
        graph_fraction = (
            pynutil.delete('fractional_part: "')
            + pynutil.insert(decimal_point)
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )

        graph_optional_sign = pynini.closure(
            pynutil.delete("negative:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )

        graph_decimal_no_sign = graph_integer + pynutil.delete(" ") + graph_fraction
        graph_decimal = graph_decimal_no_sign | (graph_optional_sign + pynutil.delete(" ") + graph_decimal_no_sign)

        delete_tokens = self.delete_tokens(graph_decimal)
        self.fst = delete_tokens.optimize()
