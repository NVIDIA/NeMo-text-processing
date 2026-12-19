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

from nemo_text_processing.text_normalization.base import Time
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_DIGIT_ARABIC,
    NEMO_SIGMA,
    TokenFst,
    convert_space,
    delete_double_quote,
    delete_field,
    get_abs_path,
    load_labels,
)
from nemo_text_processing.text_normalization.lang.de.normalizer.taggers.cardinal import CardinalFst as CardinalTagger


class TimeFst(Time):
    """
    Finite state transducer for verbalizing electronic, e.g.
        time { hours: "2" minutes: "15"} -> "zwei uhr fünfzehn"
        time { minutes: "15" hours: "2" } -> "viertel nach zwei"
        time { minutes: "15" hours: "2" } -> "fünfzehn nach zwei"
        time { hours: "14" minutes: "15"} -> "vierzehn uhr fünfzehn"
        time { minutes: "15" hours: "14" } -> "viertel nach zwei"
        time { minutes: "15" hours: "14" } -> "fünfzehn nach drei"
        time { minutes: "45" hours: "14" } -> "viertel vor drei"

    Args:
        deterministic: if True will provide a single transduction option,
        for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [
        ["hours"],
        ["hours", "field_order"],
        ["hours", "field_order", "preserve_order"],
        ["hours", "minutes"],
        ["hours", "minutes", "field_order"],
        ["hours", "minutes", "field_order", "preserve_order"],
        ["hours", "minutes", "preserve_order"],
        ["hours", "minutes", "preserve_order", "field_order"],
        ["hours", "minutes", "seconds"],
        ["hours", "minutes", "seconds", "field_order"],
        ["hours", "minutes", "seconds", "field_order", "preserve_order"],
        ["hours", "minutes", "seconds", "preserve_order"],
        ["hours", "minutes", "seconds", "preserve_order", "field_order"],
        ["hours", "minutes", "seconds", "zone"],
        ["hours", "minutes", "seconds", "zone", "field_order"],
        ["hours", "minutes", "seconds", "zone", "field_order", "preserve_order"],
        ["hours", "minutes", "seconds", "zone", "preserve_order"],
        ["hours", "minutes", "seconds", "zone", "preserve_order", "field_order"],
        ["hours", "minutes", "zone"],
        ["hours", "minutes", "zone", "field_order"],
        ["hours", "minutes", "zone", "field_order", "preserve_order"],
        ["hours", "minutes", "zone", "preserve_order"],
        ["hours", "minutes", "zone", "preserve_order", "field_order"],
        ["hours", "preserve_order"],
        ["hours", "preserve_order", "field_order"],
        ["hours", "zone"],
        ["hours", "zone", "field_order"],
        ["hours", "zone", "field_order", "preserve_order"],
        ["hours", "zone", "preserve_order"],
        ["hours", "zone", "preserve_order", "field_order"],
        ["minutes", "hours"],
        ["minutes", "hours", "field_order"],
        ["minutes", "hours", "field_order", "preserve_order"],
        ["minutes", "hours", "preserve_order"],
        ["minutes", "hours", "preserve_order", "field_order"],
        ["minutes", "hours", "zone"],
        ["minutes", "hours", "zone", "field_order"],
        ["minutes", "hours", "zone", "field_order", "preserve_order"],
        ["minutes", "hours", "zone", "preserve_order"],
        ["minutes", "hours", "zone", "preserve_order", "field_order"],
    ]

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="time", deterministic=deterministic, weight=weight)
        cardinal_tagger = CardinalTagger(deterministic=deterministic)

        # add weight so when using inverse text normalization this conversion is depriotized
        night_to_early = pynutil.add_weight(
            pynini.invert(
                pynini.string_file(
                    get_abs_path(
                        "nemo_text_processing.text_normalization.lang.de.normalizer", "data/time/hour_to_night.tsv"
                    )
                )
            ).optimize(),
            weight=0.0001,
        )
        hour_to = pynini.invert(
            pynini.string_file(
                get_abs_path("nemo_text_processing.text_normalization.lang.de.normalizer", "data/time/hour_to.tsv")
            )
        ).optimize()
        minute_to = pynini.invert(
            pynini.string_file(
                get_abs_path("nemo_text_processing.text_normalization.lang.de.normalizer", "data/time/minute_to.tsv")
            )
        ).optimize()
        time_zone_graph = pynini.invert(
            pynini.union(
                *[
                    x[1]
                    for x in load_labels(
                        get_abs_path(
                            "nemo_text_processing.text_normalization.lang.de.normalizer", "data/time/time_zone.tsv"
                        )
                    )
                ]
            )
            @ convert_space
        )

        graph_zero = pynini.invert(
            pynini.string_file(
                get_abs_path("nemo_text_processing.text_normalization.lang.de.normalizer", "data/numbers/zero.tsv")
            )
        ).optimize()
        number_verbalization = graph_zero | cardinal_tagger.two_digit_non_zero
        hour = pynutil.delete("hours: \"") + pynini.closure(NEMO_DIGIT_ARABIC, 1) + delete_double_quote
        hour_verbalized = hour @ number_verbalization @ pynini.cdrewrite(
            pynini.cross("eins", "ein"), "[BOS]", "[EOS]", NEMO_SIGMA
        ) + pynutil.insert(" uhr")
        minute = pynutil.delete("minutes: \"") + pynini.closure(NEMO_DIGIT_ARABIC, 1) + delete_double_quote
        zone = pynutil.delete("zone: \"") + time_zone_graph + delete_double_quote
        optional_zone = pynini.closure(pynini.accep(" ") + zone, 0, 1)
        second = pynutil.delete("seconds: \"") + pynini.closure(NEMO_DIGIT_ARABIC, 1) + delete_double_quote
        graph_hms = (
            hour_verbalized
            + pynini.accep(" ")
            + minute @ number_verbalization
            + pynutil.insert(" minuten")
            + pynini.accep(" ")
            + second @ number_verbalization
            + pynutil.insert(" sekunden")
            + optional_zone
        )
        graph_hms @= pynini.cdrewrite(
            pynini.cross("eins minuten", "eine minute") | pynini.cross("eins sekunden", "eine sekunde"),
            pynini.union(" ", "[BOS]"),
            "",
            NEMO_SIGMA,
        )

        min_30 = [str(x) for x in range(1, 31)]
        min_30 = pynini.union(*min_30)
        min_29 = [str(x) for x in range(1, 30)]
        min_29 = pynini.union(*min_29)

        graph_h = hour_verbalized
        graph_hm = hour_verbalized + pynini.accep(" ") + minute @ number_verbalization

        graph_m_past_h = (
            minute @ min_30 @ (number_verbalization | pynini.cross("15", "viertel"))
            + pynini.accep(" ")
            + pynutil.insert("nach ")
            # + hour @ number_verbalization
            + hour @ pynini.cdrewrite(night_to_early, "[BOS]", "[EOS]", NEMO_SIGMA) @ number_verbalization
        )
        graph_m30_h = (
            minute @ pynini.cross("30", "halb")
            + pynini.accep(" ")
            + hour @ pynini.cdrewrite(night_to_early, "[BOS]", "[EOS]", NEMO_SIGMA) @ hour_to @ number_verbalization
        )
        graph_m_to_h = (
            minute @ minute_to @ min_29 @ (number_verbalization | pynini.cross("15", "viertel"))
            + pynini.accep(" ")
            + pynutil.insert("vor ")
            + hour @ pynini.cdrewrite(night_to_early, "[BOS]", "[EOS]", NEMO_SIGMA) @ hour_to @ number_verbalization
        )

        self.graph = (
            graph_hms
            | graph_h
            | graph_hm
            | pynutil.add_weight(graph_m_past_h, weight=0.0001)
            | pynutil.add_weight(graph_m30_h, weight=0.0001)
            | pynutil.add_weight(graph_m_to_h, weight=0.0001)
        ) + optional_zone
        delete_tokens = self.delete_tokens(delete_field(self.graph, "preserve_order"))
        self.fst = delete_tokens.optimize()
