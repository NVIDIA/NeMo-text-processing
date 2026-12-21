# Copyright (c) 2021, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

from nemo_text_processing.inverse_text_normalization.de.graph_utils import GraphFst, delete_extra_space, delete_space
from nemo_text_processing.inverse_text_normalization.de.utils import get_abs_path


class TimeFst(GraphFst):
    """
    Finite state transducer for classifying time
        e.g. acht uhr e s t -> time { hours: "8" zone: "EST" }
        e.g. dreizehn uhr -> time { hours: "13" }
        e.g. dreizehn uhr zehn -> time { hours: "13" minutes: "10" }
        e.g. viertel vor zwölf -> time { minutes: "45" hours: "11" }
        e.g. viertel nach zwölf -> time { minutes: "15" hours: "12" }
        e.g. halb zwölf -> time { minutes: "30" hours: "11" }
        e.g. drei vor zwölf -> time { minutes: "57" hours: "11" }
        e.g. drei nach zwölf -> time { minutes: "03" hours: "12" }
        e.g. fünf vor halb acht -> time { minutes: "25" hours: "7" }
        e.g. drei uhr zehn minuten zehn sekunden -> time { hours: "3" minutes: "10" seconds: "10" }
        e.g. viertel sieben -> time { minutes: "15" hours: "6" }
        e.g. drei viertel sieben -> time { minutes: "45" hours: "6" }
        e.g. vierzehn uhr einunddreißig u t c minus fünf -> time { hours: "14" minutes: "31" zone: "UTC-5" }
        e.g. bis halb acht abends -> time { morphosyntactic_features: "bis" minutes: "30" hours: "7" suffix: "abends" }
        e.g. zwischen dreizehn uhr -> time { morphosyntactic_features: "zwischen" hours: "13" }

    Args:
        cardinal: CardinalFst
    """

    def __init__(self, cardinal: GraphFst):
        super().__init__(name="time", kind="classify")

        suffix_graph = pynini.string_file(get_abs_path("data/time/postpositions.tsv"))
        time_zone_graph = pynini.string_file(get_abs_path("data/time/time_zone.tsv"))
        hour_to_graph = pynini.string_file(get_abs_path("data/time/hours_downshifted.tsv"))
        minute_to_graph = pynini.string_file(get_abs_path("data/time/minutes_to.tsv"))
        prep_graph = pynini.string_file(get_abs_path("data/time/prep_conj.tsv"))
        hour_words = pynini.string_file(get_abs_path("data/time/hour.tsv"))
        minute_words = pynini.string_file(get_abs_path("data/time/minute.tsv"))
        second_words = pynini.string_file(get_abs_path("data/time/second.tsv"))
        and_words = pynini.string_file(get_abs_path("data/numbers/conjunction.tsv"))
        past_words = pynini.string_file(get_abs_path("data/time/past.tsv"))
        to_words = pynini.string_file(get_abs_path("data/time/to.tsv"))
        half_words = pynini.string_file(get_abs_path("data/time/half.tsv"))
        quarters = pynini.string_file(get_abs_path("data/time/quarters.tsv"))
        signs = pynini.string_file(get_abs_path("data/time/signs.tsv"))
        offset_half = pynini.string_file(get_abs_path("data/time/offset_half.tsv"))

        graph_number = cardinal.graph_hundred_component_at_least_one_none_zero_digit
        graph_zero = pynini.string_file(get_abs_path("data/numbers/zero.tsv"))

        labels_hour = [str(x) for x in range(1, 24)]
        labels_hour_12 = [str(x) for x in range(1, 13)]
        labels_minute = [str(x) for x in range(0, 60)]
        labels_minute_29 = [str(x) for x in range(1, 30)]

        graph_hour = graph_number @ pynini.union(*labels_hour) | graph_zero @ pynini.cross("0", "00")
        # "vierundzwanzig uhr" is only valid as a full hour, 24:xx is not a valid time
        graph_hour_24 = graph_hour | graph_number @ pynini.accep("24")
        graph_hour_12 = graph_number @ pynini.union(*labels_hour_12)
        graph_minute = (graph_number | graph_zero) @ pynini.union(*labels_minute)
        graph_minute_29 = graph_number @ pynini.union(*labels_minute_29)

        uhr = pynutil.delete(hour_words)
        minute_word = pynutil.delete(minute_words)
        second_word = pynutil.delete(second_words)
        und = pynutil.delete(and_words) + delete_space
        nach = pynutil.delete(past_words)
        vor = pynutil.delete(to_words)
        halb = pynutil.delete(half_words)

        quarter = quarters @ pynini.accep("15")
        three_quarters = quarters @ pynini.accep("45")

        final_graph_hour = pynutil.insert("hours: \"") + graph_hour + pynutil.insert("\"")
        final_graph_hour_24 = pynutil.insert("hours: \"") + graph_hour_24 + pynutil.insert("\"")
        final_graph_hour_12 = pynutil.insert("hours: \"") + graph_hour_12 + pynutil.insert("\"")
        # halb acht, viertel vor acht -> the hour is the previous one
        final_graph_hour_to = pynutil.insert("hours: \"") + hour_to_graph + pynutil.insert("\"")
        final_graph_minute = pynutil.insert("minutes: \"") + graph_minute + pynutil.insert("\"")
        final_graph_second = pynutil.insert("seconds: \"") + graph_minute + pynutil.insert("\"")

        final_suffix = delete_extra_space + pynutil.insert("suffix: \"") + suffix_graph + pynutil.insert("\"")
        final_suffix_optional = pynini.closure(final_suffix, 0, 1)

        offset = (
            signs
            + delete_space
            + ((graph_number | graph_zero) @ pynini.union(*[str(x) for x in range(0, 15)]))
            + pynini.closure(delete_space + offset_half, 0, 1)
        )
        final_time_zone = (
            delete_extra_space
            + pynutil.insert("zone: \"")
            + time_zone_graph
            + pynini.closure(delete_space + offset, 0, 1)
            + pynutil.insert("\"")
        )
        final_time_zone_optional = pynini.closure(final_time_zone, 0, 1)

        graph_h = final_graph_hour_24 + delete_space + uhr

        graph_hm = (
            final_graph_hour
            + delete_space
            + uhr
            + delete_extra_space
            + pynini.closure(und, 0, 1)
            + final_graph_minute
            + pynini.closure(delete_space + minute_word, 0, 1)
        )

        # seconds always require the unit, otherwise "drei uhr zehn" would be ambiguous
        graph_seconds = (
            delete_extra_space + pynini.closure(und, 0, 1) + final_graph_second + delete_space + second_word
        )

        graph_hms = graph_hm + graph_seconds

        graph_hs = final_graph_hour + delete_space + uhr + graph_seconds

        graph_m_past_h = (
            pynutil.insert("minutes: \"")
            + ((graph_minute_29 + pynini.closure(delete_space + minute_word, 0, 1)) | quarter)
            + pynutil.insert("\"")
            + delete_space
            + nach
            + delete_extra_space
            + final_graph_hour_12
        )

        graph_m_to_h = (
            pynutil.insert("minutes: \"")
            + (((graph_minute_29 + pynini.closure(delete_space + minute_word, 0, 1)) | quarter) @ minute_to_graph)
            + pynutil.insert("\"")
            + delete_space
            + vor
            + delete_extra_space
            + final_graph_hour_to
        )

        graph_m30_h = pynutil.insert("minutes: \"30\"") + halb + delete_extra_space + final_graph_hour_to

        # fünf vor halb acht -> 7:25, fünf nach halb acht -> 7:35
        before_half = [(str(x), str(30 - x)) for x in range(1, 15)]
        after_half = [(str(x), str(30 + x)) for x in range(1, 15)]
        graph_m_around_m30_h = (
            pynutil.insert("minutes: \"")
            + (
                (graph_number @ pynini.string_map(before_half)) + delete_space + vor
                | (graph_number @ pynini.string_map(after_half)) + delete_space + nach
            )
            + pynutil.insert("\"")
            + delete_space
            + halb
            + delete_extra_space
            + final_graph_hour_to
        )

        # viertel acht, drei viertel acht (regional: Eastern and Southern Germany, Austria)
        graph_quarter_h = (
            pynutil.insert("minutes: \"")
            + (quarter | three_quarters)
            + pynutil.insert("\"")
            + delete_extra_space
            + final_graph_hour_to
        )

        graph_colloquial = (
            graph_m_past_h | graph_m_to_h | graph_m30_h | graph_m_around_m30_h | graph_quarter_h
        ) + pynini.closure(delete_space + uhr, 0, 1)

        graph_time = (
            (graph_h | graph_hm | graph_hms | graph_hs | graph_colloquial)
            + final_suffix_optional
            + final_time_zone_optional
        )

        # fünf nachmittags (full hours without "uhr" are only converted if followed by a suffix)
        graph_time |= final_graph_hour_24 + final_suffix + final_time_zone_optional

        # Sparrowhawk's TIME class has no field for prepositions, so morphosyntactic_features is used
        prep_and_features = pynutil.insert("morphosyntactic_features: \"") + prep_graph + pynutil.insert("\"")

        graph_prepositional = prep_and_features + delete_extra_space + graph_time

        # a bare hour is never safe after a preposition (cf. "um fünf Prozent"), so minutes are required
        graph_hm_no_uhr = final_graph_hour + delete_extra_space + final_graph_minute + final_suffix_optional

        final_graph = (
            graph_time
            | graph_prepositional
            | pynutil.add_weight(prep_and_features + delete_extra_space + graph_hm_no_uhr, 0.1)
        )

        final_graph = self.add_tokens(final_graph.optimize())

        self.fst = final_graph.optimize()
