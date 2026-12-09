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

<<<<<<< HEAD
from nemo_text_processing.text_normalization.kn.graph_utils import DECIMAL_WORD, NEMO_NOT_QUOTE, NEMO_SPACE, GraphFst
=======
from nemo_text_processing.text_normalization.kn.graph_utils import (
    DECIMAL_WORD,
    MINUS_WORD,
    NEMO_NOT_QUOTE,
    NEMO_SPACE,
    GraphFst,
)
>>>>>>> 3efe6b4a (updated)


class MoneyFst(GraphFst):
    """
    Finite state transducer for verbalizing money, e.g.
        money { integer_part: "ಹನ್ನೆರಡು" currency_maj: "ರೂಪಾಯಿ" } -> ಹನ್ನೆರಡು ರೂಪಾಯಿ
        money { integer_part: "ಹನ್ನೆರಡು" currency_maj: "ರೂಪಾಯಿ" fractional_part: "ಐವತ್ತು" currency_min: "ಪೈಸೆ" } -> ಹನ್ನೆರಡು ರೂಪಾಯಿ ಐವತ್ತು ಪೈಸೆ
        money { fractional_part: "ಐವತ್ತು" currency_min: "ಪೈಸೆ" } -> ಐವತ್ತು ಪೈಸೆ
        money { integer_part: "ಒಂದು" fractional_part: "ಎರಡು ಎರಡು ಮೂರು" currency_maj: "ರೂಪಾಯಿ" } -> ಒಂದು ಬಿಂದು ಎರಡು ಎರಡು ಮೂರು ರೂಪಾಯಿ
        money { fractional_part: "ಎರಡು ಎರಡು ಮೂರು" currency_maj: "ರೂಪಾಯಿ" } -> ಬಿಂದು ಎರಡು ಎರಡು ಮೂರು ರೂಪಾಯಿ


    Args:
        cardinal: CardinalFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self):
        super().__init__(name="money", kind="verbalize")

        value = pynini.closure(NEMO_NOT_QUOTE, 1) + pynutil.delete('"')
        space = pynini.accep(NEMO_SPACE)

        self.optional_sign = pynini.closure(pynini.cross('negative: "true" ', MINUS_WORD + " "), 0, 1)

        integer = pynutil.delete('integer_part: "') + value
        major_name = pynutil.delete('currency_maj: "') + value
        fraction = pynutil.delete('fractional_part: "') + value
        minor_name = pynutil.delete('currency_min: "') + value

        major = integer + space + major_name
        minor = fraction + space + minor_name

        decimal = (
            integer + pynutil.delete(NEMO_SPACE) + pynutil.insert(f" {DECIMAL_WORD} ") + fraction + space + major_name
        )
        dot_decimal = pynutil.insert(f"{DECIMAL_WORD} ") + fraction + space + major_name
        
        body = major | (major + space + minor) | minor | decimal | dot_decimal
        self.fst = self.delete_tokens(self.optional_sign + body).optimize()
        
