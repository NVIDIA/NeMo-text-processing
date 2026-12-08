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

from nemo_text_processing.text_normalization.te.graph_utils import GraphFst
from nemo_text_processing.text_normalization.te.verbalizers.cardinal import CardinalFst
from nemo_text_processing.text_normalization.te.verbalizers.decimal import DecimalFst
from nemo_text_processing.text_normalization.te.verbalizers.fraction import FractionFst
from nemo_text_processing.text_normalization.te.verbalizers.ordinal import OrdinalFst
from nemo_text_processing.text_normalization.te.verbalizers.money import MoneyFst


class VerbalizeFst(GraphFst):
    """
    Composes other verbalizer grammars.
    For deployment, this grammar will be compiled and exported to OpenFst Finite State Archive (FAR) File.
    More details to deployment at NeMo/tools/text_processing_deployment.

    Args:
        deterministic: if True will provide a single transduction option,
            for False multiple options (used for audio-based normalization)
    """

    def __init__(self, deterministic: bool = True):
        super().__init__(name="verbalize", kind="verbalize", deterministic=deterministic)

        cardinal = CardinalFst(deterministic=deterministic)
        cardinal_graph = cardinal.fst

        decimal = DecimalFst(deterministic=deterministic)
        decimal_graph = decimal.fst

        ordinal = OrdinalFst(deterministic=deterministic)
        ordinal_graph = ordinal.fst

        fraction = FractionFst(deterministic=deterministic)
        fraction_graph = fraction.fst

        money = MoneyFst(deterministic=deterministic)
        money_graph = money.fst

        graph = (
            cardinal_graph
            | decimal_graph
            | ordinal_graph
            | fraction_graph
            | money_graph
        )

        self.fst = graph
