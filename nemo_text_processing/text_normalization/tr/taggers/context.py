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

from nemo_text_processing.text_normalization.en.graph_utils import NEMO_DIGIT, NEMO_NOT_SPACE, NEMO_SPACE, GraphFst
from nemo_text_processing.text_normalization.en.utils import load_labels
from nemo_text_processing.text_normalization.tr.graph_utils import (
    APOSTROPHE,
    SUFFIX,
    TR_ALPHA,
    TR_LOWER,
    attach_suffix,
    name_tokens,
)
from nemo_text_processing.text_normalization.tr.inflection import surface_forms
from nemo_text_processing.text_normalization.tr.utils import get_abs_path

# Words that join list items: "1., 2. ve 3. taksit"
CONNECTORS = ["ve", "veya", "ile", "ya", "da"]


def capitalized(words):
    return words + [w[0].upper() + w[1:] for w in words if w[0].islower()]


class ContextFst(GraphFst):
    """
    Finite state transducer for numbers whose reading depends on the word next to them, emitted together with that
    word as a name token, e.g.
        "5. sırada" -> tokens { name: "beşinci sırada" }
        "1., 2. ve 3. taksit" -> "birinci , ikinci ve üçüncü taksit"
        "1.sırada", "1. Dünya Savaşı" -> "birinci sırada", "birinci Dünya Savaşı"
        "XX. yüzyıl", "II. Mehmet" -> "yirminci yüzyıl", "ikinci Mehmet"
        "saat 17.30", "saat 09.00-17.30" -> "saat on yedi otuz", "saat dokuz ile on yedi otuz" (without "saat",
            "17.30" is a decimal)
        "saatte 330 km/sa" -> "saatte üç yüz otuz kilometre" (the text already says "saatte")
        "kodunuz 482913", "şifreniz: 1234-5678" -> "kodunuz dört sekiz iki dokuz bir üç", "şifreniz: bir iki üç dört,
            beş altı yedi sekiz"

    A number with a dot is an ordinal only before a lower-case word or a known noun (data/ordinals/ordinal_nouns.tsv,
    also capitalised: "Dünya", "Lig", "Kat"); at the end of a sentence ("Sırada 5.") it stays a number and a full
    stop. In lower-cased text a sentence end cannot be told from a following word, so only the known nouns count.

    Args:
        composed: dict of tagger @ verbalizer fsts for "ordinal_dot", "ordinal_roman", "time_in_context",
            "speed_after_per_word"
        cardinal: CardinalFst
        input_case: "cased" or "lower_cased"
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, composed: dict, cardinal: GraphFst, input_case: str, deterministic: bool = True):
        super().__init__(name="context", kind="classify", deterministic=deterministic)

        space = pynini.cross(pynini.closure(NEMO_SPACE, 1), NEMO_SPACE)
        punctuation = pynini.closure(pynini.union(",", ".", "?", "!", ";", ":"), 0, 1)
        # a name token's value cannot hold a double quote: a quoted word ('1. oldum"') stays outside the token
        not_quote = pynini.difference(NEMO_NOT_SPACE, '"')

        def word(first_letters):
            return first_letters + pynini.closure(not_quote)

        def word_list(words):
            return pynini.union(*words)

        # ordinals; the noun list also has capitalised nouns of fixed phrases ("1. Dünya Savaşı", "1. Lig'de")
        nouns = [row[0] for row in load_labels(get_abs_path("data/ordinals/ordinal_nouns.tsv"))]
        suffix = pynini.closure(word_list(list(surface_forms())) | APOSTROPHE + SUFFIX, 0, 1)
        noun = word_list(capitalized(nouns)) + suffix + punctuation
        following = noun if input_case == "lower_cased" else noun | word(TR_LOWER)
        ordinal_dot = composed["ordinal_dot"]
        item_separator = (
            pynini.closure(pynini.cross(",", NEMO_SPACE + ","), 0, 1)
            + space
            + pynini.closure(word_list(CONNECTORS) + space, 0, 1)
        )
        ordinals = ordinal_dot + pynini.closure(item_separator + ordinal_dot) + space + following
        ordinals |= ordinal_dot + pynutil.insert(NEMO_SPACE) + word(TR_LOWER)  # "1.sırada"
        ordinals |= composed["ordinal_roman"] + space + word(TR_ALPHA)  # "XX. yüzyıl", "II. Mehmet"

        # times, also a range after "saat" ("saat 09.00-17.30"), and speeds
        time = composed["time"] | composed["time_in_context"]
        to = pynini.closure(pynutil.delete(NEMO_SPACE), 0, 1) + pynini.cross(
            pynini.union("-", "–"), NEMO_SPACE + "ile" + NEMO_SPACE
        )
        to += pynini.closure(pynutil.delete(NEMO_SPACE), 0, 1)
        clock = word_list(capitalized(["saat"])) + space + (composed["time_in_context"] | time + to + time)
        speed = word_list(capitalized(["saatte"])) + space + composed["speed_after_per_word"]

        # codes: four to eight digits read one by one, also in dash-separated groups ("1234-5678"), after an optional
        # colon ("kodunuz: 482913"); a suffix goes on the last digit ("218456'dır" -> "... altıdır")
        digits = (NEMO_DIGIT**4 + pynini.closure(NEMO_DIGIT, 0, 4)) @ cardinal.digits
        group = (NEMO_DIGIT**2 + pynini.closure(NEMO_DIGIT, 0, 6)) @ cardinal.digits
        code = digits | group + pynini.closure(pynini.cross("-", "," + NEMO_SPACE) + group, 1)
        # words after which a number is a code: "Doğrulama kodunuz 482913"
        code_words = [row[0] for row in load_labels(get_abs_path("data/context/code_words.tsv"))]
        code_word = word_list(capitalized(code_words)) + pynini.closure(pynini.accep(":"), 0, 1)
        codes = code_word + space + (code | attach_suffix(code))

        self.graph = (ordinals | clock | speed | codes).optimize()
        self.fst = name_tokens(self.graph).optimize()
