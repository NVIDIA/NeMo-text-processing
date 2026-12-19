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
    TokenFst,
    delete_hyphen,
    delete_space,
    get_abs_path,
    insert_space,
)
from nemo_text_processing.text_normalization.base import Telephone


class TelephoneFst(Telephone):
    """
    Finite state transducer for classifying telephone numbers. Assumes conventional grouping for Metropolitan France (and overseas departments)
    (two number sequences are grouped as individual cardinals) or digit by digit (chiffre-par-chiffre) e.g.
    "zero un quatre-vingt-deux zero deux vingt-deux cinquante" -> { number_part: "01 42 02 22 50" }
    "zero un quatre deux zero deux deux deux cinq zero" -> { number_part: "01 42 02 22 50" }

    In cases where only one digit of the first pairing is admitted, assumes that the 0 was skipped.
    "une vingt-trois quatre-vingt zero six dix-sept" -> { number_part: "01 23 40 06 17" }
    """

    layout = [["number_part"]]

    def __init__(self, weight: float = 0):
        super().__init__(name="telephone", weight=weight)

        # create `single_digits` and `double_digits` graphs as these will be
        # the building blocks of possible telephone numbers
        graph_digit = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.fr.inverse_normalizer", "data/numbers/digit.tsv"
            )
        )
        graph_ties = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.fr.inverse_normalizer", "data/numbers/ties.tsv")
        )
        graph_ties_unique = pynini.string_file(
            (
                get_abs_path(
                    "nemo_text_processing.text_normalization.lang.fr.inverse_normalizer",
                    "data/numbers/ties_unique.tsv",
                )
            )
        )
        graph_teen = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.fr.inverse_normalizer", "data/numbers/teen.tsv")
        )
        graph_zero = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.fr.inverse_normalizer", "data/numbers/zero.tsv")
        )

        double_digits = pynini.union(
            graph_teen,
            graph_ties_unique,
            (graph_ties + pynutil.insert("0")),
            (graph_ties + delete_hyphen + graph_digit),
        )

        # accept `double zéro` -> `00`
        single_digits = graph_digit | graph_zero
        digit_words = pynini.union(graph_digit.optimize(), graph_zero).invert()

        doubled_digit = pynini.union(
            *[
                pynini.cross(
                    pynini.project(str(i) @ digit_words, "output")
                    + pynini.accep(" ")
                    + pynini.project(str(i) @ digit_words, "output"),
                    pynutil.insert("double ") + pynini.project(str(i) @ digit_words, "output"),
                )
                for i in range(10)
            ]
        )
        doubled_digit.invert()
        digit_twice = single_digits + pynutil.delete(" ") + single_digits
        doubled_digit @= digit_twice

        graph_first_pair = graph_zero + pynini.closure(delete_space) + graph_digit
        graph_first_pair |= pynutil.insert("0") + graph_digit  # if zero is omitted
        graph_first_pair |= doubled_digit
        graph_first_pair += (
            pynini.closure(delete_space) + insert_space
        )  # pynini.closure(delete_space) since closure allows possible gaps to be removed

        # All digits
        graph_pair_all_digits = single_digits + pynini.closure(delete_space)
        graph_pair_all_digits += single_digits
        graph_pair_all_digits |= doubled_digit

        graph_all_digits = pynini.closure(graph_pair_all_digits + pynini.closure(delete_space) + insert_space, 3, 3)
        graph_all_digits = graph_first_pair + graph_all_digits + graph_pair_all_digits

        # Paired digits
        graph_pair_digits_and_ties = double_digits | graph_pair_all_digits

        graph_digits_and_ties = pynini.closure(
            graph_pair_digits_and_ties + pynini.closure(delete_space) + insert_space, 3, 3
        )
        graph_digits_and_ties = graph_first_pair + graph_digits_and_ties + graph_pair_digits_and_ties

        number_part = pynini.union(graph_all_digits, graph_digits_and_ties)

        number_part = pynutil.insert("number_part: \"") + number_part + pynutil.insert("\"")

        graph = number_part
        final_graph = self.add_tokens(graph)
        self.fst = final_graph.optimize()
