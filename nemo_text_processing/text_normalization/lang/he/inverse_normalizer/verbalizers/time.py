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

from nemo_text_processing.text_normalization.base import Time
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_DIGIT_ARABIC,
    NEMO_NOT_QUOTE,
    TokenFst,
    delete_double_quote,
    delete_space,
    delete_zero_or_one_space,
    get_abs_path,
    insert_hyphen,
    insert_space,
)


class TimeFst(Time):
    """
    Finite state transducer for verbalizing time in Hebrew
        e.g. time { hours: "2" minutes: "55" suffix: "בלילה" } -> 2:55 בלילה
        e.g. time { hours: "2" minutes: "57" suffix: "בבוקר" } -> 2:57 בבוקר
        e.g. time { morphosyntactic_features: "ב" hours: "6" minutes: "32" suffix: "בערב" } -> ב-18:32 בערב
        e.g. time { morphosyntactic_features: "בשעה" hours: "2" minutes: "10" suffix: "בצהריים" } -> בשעה-14:10 בצהריים

    """

    layout = [
        ["hours", "minutes"],
        ["hours", "minutes", "suffix"],
        ["morphosyntactic_features", "hours", "minutes"],
        ["morphosyntactic_features", "hours", "minutes", "suffix"],
    ]

    def __init__(self, weight: float = 0):
        super().__init__(name="time", weight=weight)

        hour_to_noon = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.he.inverse_normalizer", "data/time/hour_to_noon.tsv"
            )
        )
        hour_to_evening = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.he.inverse_normalizer", "data/time/hour_to_evening.tsv"
            )
        )
        hour_to_night = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.he.inverse_normalizer", "data/time/hour_to_night.tsv"
            )
        )

        day_suffixes = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.he.inverse_normalizer", "data/time/day_suffix.tsv"
            )
        )
        day_suffixes = insert_space + pynutil.delete('suffix: "') + day_suffixes + delete_double_quote

        noon_suffixes = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.he.inverse_normalizer", "data/time/noon_suffix.tsv"
            )
        )
        noon_suffixes = insert_space + pynutil.delete('suffix: "') + noon_suffixes + delete_double_quote

        evening_suffixes = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.he.inverse_normalizer", "data/time/evening_suffix.tsv"
            )
        )
        evening_suffixes = insert_space + pynutil.delete('suffix: "') + evening_suffixes + delete_double_quote

        night_suffixes = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.he.inverse_normalizer", "data/time/night_suffix.tsv"
            )
        )
        night_suffixes = insert_space + pynutil.delete('suffix: "') + night_suffixes + delete_double_quote

        hour = (
            pynutil.delete("hours:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_DIGIT_ARABIC, 1)
            + delete_double_quote
        )

        minute = (
            pynutil.delete("minutes:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_DIGIT_ARABIC, 1)
            + delete_double_quote
        )

        prefix = (
            pynutil.delete("morphosyntactic_features:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + insert_hyphen
            + delete_double_quote
        )

        optional_prefix = pynini.closure(prefix + delete_zero_or_one_space, 0, 1)
        optional_suffix = pynini.closure(pynini.closure(delete_space) + day_suffixes, 0, 1)
        graph = hour + pynini.closure(delete_space) + pynutil.insert(":") + minute + optional_suffix

        for hour_to, suffix in zip(
            [hour_to_noon, hour_to_evening, hour_to_night],
            [noon_suffixes, evening_suffixes, night_suffixes],
        ):
            graph |= (
                hour @ hour_to
                + pynini.closure(delete_space)
                + pynutil.insert(":")
                + minute
                + pynini.closure(delete_space)
                + suffix
            )

        graph |= optional_prefix + graph
        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
