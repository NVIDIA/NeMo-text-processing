# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# Copyright 2015 and onwards Google, Inc.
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
    NEMO_NOT_QUOTE,
    TokenFst,
    delete_double_quote,
    insert_space,
)
from nemo_text_processing.text_normalization.lang.vi.graph_utils import delete_space
from nemo_text_processing.text_normalization.base import Telephone


class TelephoneFst(Telephone):
    """
    Finite state transducer for verbalizing telephone, e.g.
        telephone { number_part: "123-123-5678" } -> 123-123-5678
        telephone { country_code: "+84" number_part: "936-555-449" } -> +84 936-555-449
        telephone { number_part: "192.168.0.1" } -> 192.168.0.1
        telephone { number_part: "1234 5678 9101 2345" } -> 1234 5678 9101 2345
        telephone { number_part: "x86" } -> x86
    """

    layout = [["country_code", "number_part"], ["number_part"]]

    def __init__(self, weight: float = 0):
        super().__init__(name="telephone", weight=weight)

        number_part = pynutil.delete('number_part: "') + pynini.closure(NEMO_NOT_QUOTE, 1) + delete_double_quote

        # Optional country code
        country_code = (
            pynutil.delete('country_code: "')
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
            + pynini.closure(delete_space)
            + insert_space
        )

        optional_country_code = pynini.closure(country_code, 0, 1)

        graph = optional_country_code + number_part

        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
