# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# Copyright (c) 2026, Doruk Dumlu.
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
from pynini.lib import pynutil, rewrite

from nemo_text_processing.text_normalization.en.graph_utils import (
    NEMO_CHAR,
    NEMO_DIGIT,
    NEMO_SPACE,
    GraphFst,
)
from nemo_text_processing.text_normalization.en.utils import load_labels
from nemo_text_processing.text_normalization.tr.graph_utils import APOSTROPHE, SUFFIX, attach_suffix
from nemo_text_processing.text_normalization.tr.inflection import inflect_last_number_word, locative_word
from nemo_text_processing.text_normalization.tr.utils import get_abs_path

# Denominators read the Turkish way, denominator first in the locative: "3/4" -> "dörtte üç"
NAMED_DENOMINATORS = list(range(2, 101)) + [1000]


class FractionFst(GraphFst):
    """
    Finite state transducer for classifying fractions, e.g.
        "3/4" -> fraction { denominator: "dörtte" numerator: "üç" preserve_order: true }
        "2 1/2" -> fraction { integer_part: "iki" denominator: "ikide" numerator: "bir" preserve_order: true }
        "3/4'ü" -> fraction { denominator: "dörtte" numerator: "üçü" preserve_order: true }
        "½" -> fraction { denominator: "ikide" numerator: "bir" preserve_order: true }
        "7/365" -> fraction { numerator: "yedi" denominator: "üç yüz altmış beş" morphosyntactic_features: "bölü" }

    Turkish reads a fraction denominator first, in the locative: "1/2" is "ikide bir", "1/100" is "yüzde bir". The
    tagger emits the denominator first and keeps the order with preserve_order. An fst cannot swap two unbounded
    strings, so proper fractions with denominators 2-100 and 1000 are enumerated. Any other a/b ("7/365",
    "140/90") is read "a bölü b" ("divided by"), marked with morphosyntactic_features.

    Args:
        cardinal: CardinalFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, cardinal: GraphFst, deterministic: bool = True):
        super().__init__(name="fraction", kind="classify", deterministic=deterministic)

        to_locative = cardinal.graph @ inflect_last_number_word(locative_word)
        plain_number = ((NEMO_DIGIT - "0") + pynini.closure(NEMO_DIGIT)) @ cardinal.graph
        numerator = ((NEMO_DIGIT - "0") + pynini.closure(NEMO_DIGIT, 0, 2)) @ cardinal.graph

        # Each branch inserts its spoken denominator and copies the input, restricted to proper fractions ("140/90"
        # is not "doksanda yüz kırk"); one composition then reads the numerator and any suffix, which goes on the
        # numerator, the last word read ("3/4'ü" -> "dörtte üçü").
        branches = []
        for denominator in NAMED_DENOMINATORS:
            spoken = rewrite.top_rewrite(str(denominator), to_locative)
            proper = pynini.union(*[str(n) for n in range(1, min(denominator, 1000))])
            branches.append(
                pynutil.insert(f'denominator: "{spoken}" numerator: "')
                + proper
                + f"/{denominator}"
                + pynini.closure(APOSTROPHE + SUFFIX, 0, 1)
            )
        read_numerator = numerator + pynutil.delete("/" + pynini.closure(NEMO_DIGIT, 1))
        read_numerator |= attach_suffix(read_numerator)
        no_digits = pynini.closure(pynini.difference(NEMO_CHAR, NEMO_DIGIT))
        named = pynini.compose(pynini.union(*branches).optimize(), no_digits + read_numerator)
        named += pynutil.insert('" preserve_order: true')

        symbols = []
        for symbol, num, den in load_labels(get_abs_path("data/fractions/fraction_symbols.tsv")):
            spoken_den = rewrite.top_rewrite(den, to_locative)
            spoken_num = rewrite.top_rewrite(num, cardinal.graph)
            symbols.append(
                pynini.cross(symbol, f'denominator: "{spoken_den}" numerator: "{spoken_num}" preserve_order: true')
            )
        symbols = pynini.union(*symbols)

        # "a/b" read "a bölü b"; also used by MeasureFst ("140/90 mmHg")
        self.division = (
            pynutil.insert('numerator: "')
            + plain_number
            + pynini.cross("/", '" denominator: "')
            + plain_number
            + pynutil.insert('" morphosyntactic_features: "bölü"')
        ).optimize()

        # a named fraction is preferred to "bölü" where both apply ("3/4")
        fraction = named | symbols | pynutil.add_weight(self.division, 0.1)
        integer_part = pynutil.insert('integer_part: "') + plain_number + pynutil.insert('" ')
        # "2 1/2" needs the space ("140/90" is not "1" and "40/90"); "2½" does not
        mixed = integer_part + pynutil.delete(NEMO_SPACE) + named
        mixed |= integer_part + pynini.closure(pynutil.delete(NEMO_SPACE), 0, 1) + symbols

        self.graph = (fraction | mixed).optimize()
        self.fst = self.add_tokens(self.graph).optimize()
