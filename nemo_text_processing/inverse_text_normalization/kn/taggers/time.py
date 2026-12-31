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

from nemo_text_processing.inverse_text_normalization.kn.graph_utils import (
    GraphFst,
    delete_required_space,
    delete_space,
    insert_field,
    insert_space,
    integer_to_kannada,
)
from nemo_text_processing.inverse_text_normalization.kn.utils import get_abs_path


class TimeFst(GraphFst):
    """
    Finite state transducer for classifying Kannada clock times, e.g.
        ಐದು ಗಂಟೆ ಮೂವತ್ತು ನಿಮಿಷ -> time { hours: "೫" minutes: "೩೦" }
        ಸಂಜೆ ಐದೂವರೆಗೆ -> time { suffix: "ಸಂಜೆ" hours: "೫" minutes: "೩೦" morphosyntactic_features: "ಕ್ಕೆ" }

    "ಐದು ಗಂಟೆ" is both five o'clock and five hours, and is written ೫ ಗಂಟೆ in either case, so whole hours stay with the
    cardinal grammar. "ಐದೂವರೆ ಗಂಟೆ" becomes ೫:೩೦ only after a part of the day, or with the dative ಗಂಟೆಗೆ ("at").

    Args:
        cardinal: CardinalFst
    """

    def __init__(self, cardinal: GraphFst):
        super().__init__(name="time", kind="classify")

        def load(name: str) -> pynini.FstLike:
            return pynini.string_file(get_abs_path(f"data/time/{name}.tsv"))

        def word(name: str) -> pynini.FstLike:
            return delete_space + pynutil.delete(load(name).project("input"))

        hours = pynini.union(*[integer_to_kannada(i) for i in range(1, 25)]).optimize()
        # minutes and seconds are padded to two digits
        sixty = pynini.union(*[integer_to_kannada(i).rjust(2, "೦") for i in range(60)]).optimize()
        padded = (
            cardinal.graph_teens_and_ties | pynutil.insert("೦") + (cardinal.graph_digit | cardinal.graph_zero)
        ) @ sixty

        hour = insert_field("hours", cardinal.graph_two_digit @ hours)
        space = delete_required_space + insert_space
        minute = insert_field("minutes", padded)
        second = insert_field("seconds", padded)
        # "at": ಗಂಟೆಗೆ, ನಿಮಿಷಕ್ಕೆ -> ಕ್ಕೆ after the digits
        dative = delete_space + insert_space + insert_field("morphosyntactic_features", load("dative"))

        hour_minute = hour + word("hour") + space + minute
        spoken_out = pynini.union(
            hour_minute + (word("minute") | dative),
            hour_minute + word("minute") + space + second + (word("second") | dative),
        )

        quarter_hour = (
            insert_field("hours", cardinal.graph_with_lengthened_ending @ hours)
            + insert_space  # but not "ಎರಡೂ ಕಾಲು", both legs
            + insert_field("minutes", load("quarters").invert())
        )
        at_quarter_hour = quarter_hour + dative

        day_part = insert_field("suffix", load("day_parts").project("input")) + space
        # ಸಂಜೆ ಐದೂವರೆಗೆ, without ಗಂಟೆ
        short_dative = insert_space + pynutil.insert('morphosyntactic_features: "ಕ್ಕೆ"') + pynutil.delete("ಗೆ")
        in_day_part = pynini.union(
            spoken_out, at_quarter_hour, quarter_hour + pynini.closure(word("hour") | short_dative, 0, 1)
        )

        self.graph_spoken_in_day_part = (
            day_part + (spoken_out | quarter_hour + word("hour"))
        ).optimize()  # for ContextFst
        graph = spoken_out | at_quarter_hour | day_part + in_day_part
        self.fst = self.add_tokens(graph).optimize()
