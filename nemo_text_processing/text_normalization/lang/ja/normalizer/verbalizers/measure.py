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
from nemo_text_processing.text_normalization.base import Measure


class MeasureFst(Measure):
    """
    Finite state transducer for verbalizing Japanese measure tokens.

    Examples:
        measure { cardinal { integer: "五" } units: "キロ" preserve_order: true } -> 五キロ
        measure { cardinal { integer: "時速六十" } units: "キロ" preserve_order: true } -> 時速六十キロ
        measure { cardinal { integer: "秒速五十" } units: "メートル" preserve_order: true } -> 秒速五十メートル
    """

    layout = [
        ["cardinal", "units"],
        ["cardinal", "units", "preserve_order"],
        ["decimal", "units"],
        ["decimal", "units", "preserve_order"],
        ["fraction", "units"],
        ["fraction", "units", "preserve_order"],
    ]

    def __init__(
        self,
        cardinal: TokenFst,
        decimal: TokenFst,
        fraction: TokenFst,
        deterministic: bool = True,
        weight: float = 0,
    ):
        super().__init__(name="measure", deterministic=deterministic, weight=weight)

        unit = (
            pynini.closure(delete_space)
            + pynutil.delete('units: "')
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )
        number = cardinal.fst | decimal.fst | fraction.fst

        graph = delete_field(number + unit, "preserve_order")

        self.fst = self.delete_tokens(graph.optimize()).optimize()
