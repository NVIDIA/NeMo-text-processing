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

from nemo_text_processing.inverse_text_normalization.de.graph_utils import (
    NEMO_SIGMA,
    NEMO_SPACE,
    TO_UPPER,
    GraphFst,
    convert_space,
)
from nemo_text_processing.inverse_text_normalization.de.utils import get_abs_path


class SerialFst(GraphFst):
    """
    Finite state transducer for classifying serials: spelled letters and numbers written as one code.
    Numbers are read as a cardinal or digit by digit. Letters and numbers next to each other are glued,
    "strich" / "bindestrich" become "-", "schrägstrich" / "slash" become "/".
        e.g. a vier -> tokens { name: "A4" }
        e.g. h achthundert -> tokens { name: "H800" }
        e.g. a drei zwei null -> tokens { name: "A320" }
        e.g. a k strich siebenundvierzig -> tokens { name: "AK-47" }
        e.g. eins strich zwei strich drei -> tokens { name: "1-2-3" }
        e.g. einunddreißig schrägstrich hundert -> tokens { name: "31/100" }
        e.g. ein drei d film -> ein tokens { name: "3D" } film
        e.g. eins schrägstrich zwei schrägstrich drei -> tokens { name: "1/2/3" }

    Args:
        cardinal: CardinalFst
    """

    def __init__(self, cardinal: GraphFst):
        super().__init__(name="serial", kind="classify")

        delete_one_space = pynutil.delete(NEMO_SPACE)

        articles = pynini.string_file(get_abs_path("data/serial/articles.tsv"))

        graph_digit = pynini.string_file(get_abs_path("data/numbers/digits.tsv"))
        graph_digit |= pynini.string_file(get_abs_path("data/numbers/zero.tsv"))
        graph_digit = pynini.difference(NEMO_SIGMA, articles) @ graph_digit
        graph_string_of_digits = graph_digit + pynini.closure(delete_one_space + graph_digit)

        cardinal_graph = (pynini.difference(NEMO_SIGMA, articles) @ cardinal.graph_no_exception).optimize()

        remove_separators = pynini.cdrewrite(pynutil.delete("."), "", "", NEMO_SIGMA)
        cardinal_no_separators = (cardinal_graph @ remove_separators).optimize()

        num_graph = (pynutil.add_weight(cardinal_no_separators, 0.01) | graph_string_of_digits).optimize()

        delimiter_words = pynini.string_file(get_abs_path("data/serial/delimiters.tsv"))
        slash_words = delimiter_words @ pynini.accep("/")

        delimiter = delete_one_space + delimiter_words + delete_one_space

        alphas = TO_UPPER + pynini.closure(delete_one_space + TO_UPPER)

        # two numbers are only joined by a delimiter, otherwise "hundert zwanzig" could become "10020"
        letter_num = alphas + (delete_one_space | delimiter) + num_graph
        num_letter = num_graph + (delete_one_space | delimiter) + alphas
        next_alpha_or_num = pynini.closure(
            (
                (delete_one_space | delimiter)
                + alphas
                + pynini.closure((delete_one_space | delimiter) + num_graph, 0, 1)
            )
            | (delimiter + num_graph)
        )

        serial_graph = letter_num + next_alpha_or_num
        serial_graph |= num_letter + next_alpha_or_num
        serial_graph |= (
            num_graph + delimiter + num_graph + delimiter + num_graph + pynini.closure(delimiter + num_graph)
        )

        serial_graph = (
            pynini.closure((serial_graph | num_graph | alphas) + delimiter)
            + serial_graph
            + pynini.closure(delimiter + (serial_graph | num_graph | alphas))
        )

        # Numbers separated only by slashes (e.g. 31/31/100, 123/261788/2021)
        serial_graph |= num_graph + pynini.closure(
            delete_one_space + slash_words + delete_one_space + num_graph,
            1,
        )

        self.graph = serial_graph.optimize()
        graph = pynutil.insert("name: \"") + convert_space(self.graph) + pynutil.insert("\"")
        self.fst = graph.optimize()
