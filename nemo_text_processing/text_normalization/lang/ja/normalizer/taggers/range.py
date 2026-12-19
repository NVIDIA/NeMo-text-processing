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
    NEMO_DIGIT_ARABIC,
    TokenFst,
    delete_space,
    get_abs_path,
)
from nemo_text_processing.text_normalization.lang.ja.normalizer.verbalizers.cardinal import (
    CardinalFst as CardinalVerbalizer,
)
from nemo_text_processing.text_normalization.lang.ja.normalizer.verbalizers.date import DateFst as DateVerbalizer
from nemo_text_processing.text_normalization.lang.ja.normalizer.verbalizers.decimal import (
    DecimalFst as DecimalVerbalizer,
)
from nemo_text_processing.text_normalization.lang.ja.normalizer.verbalizers.fraction import (
    FractionFst as FractionVerbalizer,
)
from nemo_text_processing.text_normalization.lang.ja.normalizer.verbalizers.measure import (
    MeasureFst as MeasureVerbalizer,
)
from nemo_text_processing.text_normalization.lang.ja.normalizer.verbalizers.money import MoneyFst as MoneyVerbalizer
from nemo_text_processing.text_normalization.lang.ja.normalizer.verbalizers.time import TimeFst as TimeVerbalizer
from nemo_text_processing.text_normalization.base import Range


class RangeFst(Range):
    """
    Finite state transducer for classifying Japanese ranges.

    Examples:
        2-5 -> tokens { name: "二から五" }
        10:00-11:00 -> tokens { name: "十時から十一時" }
        3kg-6kg -> tokens { name: "三キロから六キロ" }

    Args:
        cardinal: cardinal tagger
        date: date tagger
        time: time tagger
        money: money tagger
        measure: measure tagger
        deterministic: if True will provide a single transduction option,
            for False multiple transductions are generated
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [["name"]]

    def __init__(
        self,
        cardinal: TokenFst,
        date: TokenFst,
        time: TokenFst,
        money: TokenFst,
        measure: TokenFst,
        deterministic: bool = True,
        weight: float = 0,
    ):
        super().__init__(name="range", deterministic=deterministic, weight=weight)

        cardinal_verbalizer = CardinalVerbalizer(deterministic=deterministic)
        decimal_verbalizer = DecimalVerbalizer(deterministic=deterministic)
        fraction_verbalizer = FractionVerbalizer(deterministic=deterministic)
        measure_verbalizer = MeasureVerbalizer(
            cardinal=cardinal_verbalizer,
            decimal=decimal_verbalizer,
            fraction=fraction_verbalizer,
            deterministic=deterministic,
        )
        cardinal = cardinal.fst @ cardinal_verbalizer.fst
        date = date.fst @ DateVerbalizer(deterministic=deterministic).fst
        time = time.fst @ TimeVerbalizer(deterministic=deterministic).fst
        money = money.fst @ MoneyVerbalizer(decimal=decimal_verbalizer, deterministic=deterministic).fst
        measure = measure.fst @ measure_verbalizer.fst

        separator = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.ja.normalizer", "data/range/separator.tsv")
        )
        sep_to_kara = pynini.closure(delete_space) + separator + pynini.closure(delete_space)

        endpoint = cardinal | date | time | money | measure
        graph = endpoint + sep_to_kara + endpoint

        # Some range suffixes, such as 人 and 歳, do not have a dedicated
        # semiotic class. Keep them as range-specific cardinal patterns.
        suffix = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.ja.normalizer", "data/range/suffix.tsv")
        )
        cardinal_pair = cardinal + sep_to_kara + cardinal
        cardinal_range = cardinal_pair + pynini.closure(suffix, 0, 1)
        graph |= cardinal_range
        graph |= (
            cardinal
            + pynini.string_file(
                get_abs_path("nemo_text_processing.text_normalization.lang.ja.normalizer", "data/range/operator.tsv")
            )
            + cardinal
        )

        # Normalize English-style decade suffixes before reusing the date graph.
        year_alias = (
            NEMO_DIGIT_ARABIC**4
            + pynini.string_file(
                get_abs_path(
                    "nemo_text_processing.text_normalization.lang.ja.normalizer", "data/range/year_suffix.tsv"
                )
            )
        ) @ date
        graph |= pynutil.add_weight(year_alias + sep_to_kara + year_alias, -0.5)

        self.graph = graph.optimize()
        self.fst = (pynutil.insert('name: "') + self.graph + pynutil.insert('"')).optimize()
