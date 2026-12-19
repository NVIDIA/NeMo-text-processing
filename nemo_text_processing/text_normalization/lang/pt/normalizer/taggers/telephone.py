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
    NEMO_SPACE,
    TokenFst,
    delete_space,
    get_abs_path,
    insert_space,
)
from nemo_text_processing.text_normalization.base import Telephone


class TelephoneFst(Telephone):
    """
    Finite state transducer for classifying pt-BR telephone and IP formats, e.g.
        (11) 99999-8888 -> telephone { number_part: "um um nove nove nove nove nove oito oito oito oito" }
        +55 11 3333-4444 -> telephone { country_code: "mais cinco cinco" number_part: "um um três três três três quatro quatro quatro quatro" }
        192.168.1.1 -> telephone { number_part: "um nove dois ponto um seis oito ponto um ponto um" }
    """

    layout = [
        ["country_code", "number_part"],
        ["country_code", "number_part", "extension"],
        ["number_part"],
        ["number_part", "extension"],
    ]

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="telephone", deterministic=deterministic, weight=weight)

        digit = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.pt.normalizer", "data/numbers/digit.tsv")
        ).optimize()
        zero = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.pt.normalizer", "data/numbers/zero.tsv")
        ).optimize()
        single_digits = (digit | zero).optimize()

        # Only strip grouping punctuation between digit blocks; do not delete spaces
        # (deleting spaces would glue spoken digit words together in the output).
        separators = pynini.union("-", ".")
        # Optional separator after country / prompt (still allow +55 11 …).
        delete_optional_sep = pynini.closure(pynutil.delete(separators), 0, 1)
        # Require an explicit separator between local digit blocks so plain long cardinals
        # (e.g. 3022110709) are not misclassified as telephone.
        delete_required_separator = pynutil.delete(separators)
        delete_optional_spaces = pynini.closure(delete_space, 0)

        def n_digits(n: int):
            return pynini.closure(single_digits + insert_space, n - 1, n - 1) + single_digits

        country_digits = n_digits(1) | n_digits(2) | n_digits(3)
        country_code = pynini.cross("+", "mais ") + country_digits

        ip_prompts = pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.pt.normalizer", "data/telephone/ip_prompt.tsv")
        )
        telephone_prompts = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.pt.normalizer", "data/telephone/telephone_prompt.tsv"
            )
        )
        tel_prompt_sequence = telephone_prompts + NEMO_SPACE + pynini.closure(country_code, 0, 1)

        country_code_graph = (
            pynutil.insert('country_code: "')
            + (country_code | ip_prompts | tel_prompt_sequence)
            + delete_optional_sep
            + pynutil.insert('"')
        )

        area_code = (pynutil.delete("(") + n_digits(2) + pynutil.delete(")")) | n_digits(2)

        eleven_digit_graph = (
            area_code
            + delete_optional_spaces
            + insert_space
            + n_digits(5)
            + delete_required_separator
            + insert_space
            + n_digits(4)
        )
        ten_digit_graph = (
            area_code
            + delete_optional_spaces
            + insert_space
            + n_digits(4)
            + delete_required_separator
            + insert_space
            + n_digits(4)
        )
        nine_digit_graph = n_digits(5) + delete_required_separator + insert_space + n_digits(4)
        eight_digit_graph = n_digits(4) + delete_required_separator + insert_space + n_digits(4)
        seven_digit_graph = n_digits(3) + delete_required_separator + insert_space + n_digits(4)

        digit_to_str_graph = single_digits + pynini.closure(insert_space + single_digits, 0, 2)
        ip_graph = digit_to_str_graph + (pynini.cross(".", " ponto ") + digit_to_str_graph) ** 3

        number_part = (
            eleven_digit_graph
            | ten_digit_graph
            | nine_digit_graph
            | eight_digit_graph
            | seven_digit_graph
            | pynutil.add_weight(ip_graph, 0.01)
        )
        number_part = pynutil.insert('number_part: "') + number_part + pynutil.insert('"')

        # "ramal" -> spoken "ramal …"; "extensão" / "ext." -> spoken "extensão …" (not "ext." letter-by-letter).
        ext_core = n_digits(1) + pynini.closure(insert_space + n_digits(1), 0, 3)
        extension_intro = delete_optional_spaces + (
            (pynutil.delete("ramal") + delete_optional_spaces + pynutil.insert("ramal "))
            | (
                (pynutil.delete("extensão") | pynutil.delete("ext."))
                + delete_optional_spaces
                + pynutil.insert("extensão ")
            )
        )
        ext_graph = pynutil.insert('extension: "') + extension_intro + ext_core + pynutil.insert('"')

        graph = (
            pynini.closure(country_code_graph + delete_optional_spaces + insert_space, 0, 1)
            + number_part
            + pynini.closure(delete_optional_spaces + insert_space + ext_graph, 0, 1)
        )

        self.fst = self.add_tokens(graph).optimize()
