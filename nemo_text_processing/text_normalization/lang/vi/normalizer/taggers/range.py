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

from nemo_text_processing.text_normalization.base.graph_utils import NEMO_SPACE, TokenFst, delete_space
from nemo_text_processing.text_normalization.lang.vi.normalizer.verbalizers.cardinal import (
    CardinalFst as CardinalVerbalizer,
)
from nemo_text_processing.text_normalization.lang.vi.normalizer.verbalizers.date import DateFst as DateVerbalizer
from nemo_text_processing.text_normalization.lang.vi.normalizer.verbalizers.decimal import (
    DecimalFst as DecimalVerbalizer,
)
from nemo_text_processing.text_normalization.lang.vi.normalizer.verbalizers.fraction import (
    FractionFst as FractionVerbalizer,
)
from nemo_text_processing.text_normalization.lang.vi.normalizer.verbalizers.measure import (
    MeasureFst as MeasureVerbalizer,
)
from nemo_text_processing.text_normalization.lang.vi.normalizer.verbalizers.money import MoneyFst as MoneyVerbalizer
from nemo_text_processing.text_normalization.lang.vi.normalizer.verbalizers.time import TimeFst as TimeVerbalizer
from nemo_text_processing.text_normalization.base import Range


class RangeFst(Range):
    """
    Finite state transducer for classifying Vietnamese ranges with dash "-"
    Examples:
        10k-20k -> tokens { name: "mười nghìn đến hai mười nghìn" }
        10h-8h -> tokens { name: "mười giờ đến tám giờ" }
        10$-20$ -> tokens { name: "mười đô la đến hai mười đô la" }

    Args:
        time: time tagger
        date: date tagger
        decimal: decimal tagger
        money: money tagger
        measure: measure tagger
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [["name"]]

    def __init__(
        self,
        time: TokenFst,
        date: TokenFst,
        decimal: TokenFst,
        money: TokenFst,
        measure: TokenFst,
        deterministic: bool = True,
        weight: float = 0,
    ):
        super().__init__(name="range", deterministic=deterministic, weight=weight)

        cardinal_verbalizer = CardinalVerbalizer(deterministic=deterministic)
        decimal_verbalizer = DecimalVerbalizer(cardinal_verbalizer, deterministic=deterministic)
        measure_verbalizer = MeasureVerbalizer(
            decimal=decimal_verbalizer,
            cardinal=cardinal_verbalizer,
            fraction=FractionVerbalizer(deterministic=deterministic),
            deterministic=deterministic,
        )
        time = pynini.compose(time.fst, TimeVerbalizer(deterministic=deterministic).fst)
        date = pynini.compose(date.fst, DateVerbalizer(deterministic=deterministic).fst)
        decimal = pynini.compose(decimal.fst, decimal_verbalizer.fst)
        money = pynini.compose(money.fst, MoneyVerbalizer(deterministic=deterministic).fst)
        measure = pynini.compose(measure.fst, measure_verbalizer.fst)

        # Pattern: X-Y -> X đến Y
        # This will handle time ranges, date ranges, decimal ranges, and money ranges with dash
        range_pattern = (
            (time | date | decimal | money | measure)
            + pynini.closure(delete_space, 0, 1)
            + pynini.cross("-", " đến ")
            + pynini.closure(delete_space, 0, 1)
            + (time | date | decimal | money | measure)
        )

        self.graph = range_pattern

        # Convert to final FST format
        self.graph = self.graph.optimize()
        graph = pynutil.insert("name: \"") + self.graph + pynutil.insert("\"")
        self.fst = graph.optimize()
