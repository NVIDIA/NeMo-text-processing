# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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
    NEMO_NOT_QUOTE,
    GraphFst,
    delete_space,
    insert_space,
)


class TelephoneFst(GraphFst):
    """
    Finite state transducer for verbalizing telephone, formatted according to DIN 5008.
        telephone { number_part: "112" } -> 112
        telephone { number_part: "089 123456" } -> 089 123456
        telephone { number_part: "0180 2 123456" } -> 0180 2 123456
        telephone { country_code: "+49" number_part: "30 79397172" } -> +49 30 79397172
        telephone { number_part: "0211 345678" extension: "-24" } -> 0211 345678-24
        telephone { country_code: "+49" number_part: "30 79397172" extension: "-23" } -> +49 30 79397172-23
        telephone { number_part: "192.168.0.1" } -> 192.168.0.1
        telephone { number_part: "4111 1111 1111 1111" } -> 4111 1111 1111 1111
    """

    def __init__(self):
        super().__init__(name="telephone", kind="verbalize")

        number_part = pynutil.delete('number_part: "') + pynini.closure(NEMO_NOT_QUOTE, 1) + pynutil.delete('"')
        optional_country_code = pynini.closure(
            pynutil.delete('country_code: "')
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + pynutil.delete('"')
            + delete_space
            + insert_space,
            0,
            1,
        )
        optional_extension = pynini.closure(
            delete_space + pynutil.delete('extension: "') + pynini.closure(NEMO_NOT_QUOTE, 1) + pynutil.delete('"'),
            0,
            1,
        )

        graph_telephone = optional_country_code + number_part + optional_extension

        delete_tokens = self.delete_tokens(graph_telephone)
        self.fst = delete_tokens.optimize()
