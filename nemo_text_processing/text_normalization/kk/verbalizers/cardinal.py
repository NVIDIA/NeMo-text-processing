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

from nemo_text_processing.text_normalization.en.graph_utils import NEMO_NOT_QUOTE, NEMO_SIGMA, GraphFst, delete_space


class CardinalFst(GraphFst):
    """
    Finite state transducer for verbalizing cardinals, e.g.
        cardinal { negative: "true" integer: "жиырма үш" } -> минус жиырма үш
        cardinal { integer: "он" morphosyntactic_features: "ға" } -> онға
        cardinal { integer: "қырық" morphosyntactic_features: "ы" } -> қырқы

    Args:
        deterministic: if True will provide a single transduction option,
            for False multiple options (used for audio-based normalization)
    """

    def __init__(self, deterministic: bool = True):
        super().__init__(name="cardinal", kind="verbalize", deterministic=deterministic)

        optional_sign = pynini.closure(pynini.cross("negative: \"true\"", "минус ") + delete_space, 0, 1)
        integer = (
            pynutil.delete("integer:")
            + delete_space
            + pynutil.delete("\"")
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + pynutil.delete("\"")
        )
        ending = (
            delete_space
            + pynutil.delete("morphosyntactic_features:")
            + delete_space
            + pynutil.delete("\"")
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + pynutil.delete("\"")
        )
        # "қырық" (forty) drops its second vowel before an ending that starts with a vowel, e.g. 40-ы -> "қырқы".
        drop_vowel = pynini.cdrewrite(pynini.cross("қырық", "қырқ"), "", pynini.union("ы", "і"), NEMO_SIGMA)
        self.numbers = (optional_sign + integer + pynini.closure(ending, 0, 1)) @ drop_vowel
        self.fst = self.delete_tokens(self.numbers).optimize()
