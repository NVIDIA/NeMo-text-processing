# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# Copyright (c) 2026, Doruk Dumlu.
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

from nemo_text_processing.text_normalization.en.graph_utils import GraphFst
from nemo_text_processing.text_normalization.en.verbalizers.whitelist import WhiteListFst
from nemo_text_processing.text_normalization.tr.verbalizers.cardinal import CardinalFst
from nemo_text_processing.text_normalization.tr.verbalizers.date import DateFst
from nemo_text_processing.text_normalization.tr.verbalizers.decimal import DecimalFst
from nemo_text_processing.text_normalization.tr.verbalizers.fraction import FractionFst
from nemo_text_processing.text_normalization.tr.verbalizers.measure import MeasureFst
from nemo_text_processing.text_normalization.tr.verbalizers.money import MoneyFst
from nemo_text_processing.text_normalization.tr.verbalizers.ordinal import OrdinalFst
from nemo_text_processing.text_normalization.tr.verbalizers.telephone import TelephoneFst
from nemo_text_processing.text_normalization.tr.verbalizers.time import TimeFst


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
        decimal = DecimalFst(deterministic=deterministic)
        fraction = FractionFst(deterministic=deterministic)
        # range, serial, context and whitelist tokens are name tokens, verbalized by WordFst in VerbalizeFinalFst
        graph = (
            cardinal.fst
            | decimal.fst
            | fraction.fst
            | OrdinalFst(deterministic=deterministic).fst
            | MeasureFst(cardinal=cardinal, decimal=decimal, fraction=fraction, deterministic=deterministic).fst
            | MoneyFst(deterministic=deterministic).fst
            | DateFst(deterministic=deterministic).fst
            | TimeFst(deterministic=deterministic).fst
            | TelephoneFst(deterministic=deterministic).fst
            | WhiteListFst(deterministic=deterministic).fst
        )
        self.fst = graph
