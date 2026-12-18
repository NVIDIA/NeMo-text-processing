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

from nemo_text_processing.inverse_text_normalization.te.graph_utils import GraphFst
from nemo_text_processing.inverse_text_normalization.te.verbalizers.cardinal import CardinalFst
from nemo_text_processing.inverse_text_normalization.te.verbalizers.decimal import DecimalFst
from nemo_text_processing.inverse_text_normalization.te.verbalizers.fraction import FractionFst
from nemo_text_processing.inverse_text_normalization.te.verbalizers.money import MoneyFst
from nemo_text_processing.inverse_text_normalization.te.verbalizers.ordinal import OrdinalFst
from nemo_text_processing.inverse_text_normalization.te.verbalizers.word import WordFst


class VerbalizeFst(GraphFst):
    """
    Final verbalization grammar for Telugu ITN cardinal, decimal, ordinal, and fraction processing.
    """

    def __init__(self):
        super().__init__(name="verbalize", kind="verbalize")

        decimal_graph = DecimalFst().fst
        cardinal_graph = CardinalFst().fst
        ordinal_graph = OrdinalFst().fst
        fraction_graph = FractionFst().fst
        money_graph = MoneyFst().fst
        word_graph = WordFst().fst
        self.fst = (
            decimal_graph | cardinal_graph | ordinal_graph | fraction_graph | money_graph | word_graph
        ).optimize()
