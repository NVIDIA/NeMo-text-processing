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
from nemo_text_processing.text_normalization.tr.graph_utils import TR_ALPHA, TR_LOWER, attach_suffix, name_tokens
from nemo_text_processing.text_normalization.tr.inflection import surface_forms
from nemo_text_processing.text_normalization.tr.utils import get_abs_path

# Words after which a number is a code, read digit by digit: "Doğrulama kodunuz 482913"
CODE_WORDS = [
    "kod",
    "kodu",
    "kodunuz",
    "kodum",
    "şifre",
    "şifreniz",
    "şifrem",
    "parola",
    "parolanız",
    "pin",
    "PIN",
    "OTP",
]
# Words that join list items: "1., 2. ve 3. taksit"
CONNECTORS = ["ve", "veya", "ile", "ya", "da"]


def capitalized(words):
    return words + [w[0].upper() + w[1:] for w in words if w[0].islower()]


class ContextFst(GraphFst):
    """
    Finite state transducer for numbers whose reading depends on the word next to them, emitted (with that word)
    as name tokens, e.g.
        "5. sırada" -> tokens { name: "beşinci" } tokens { name: "sırada" }
        "1., 2. ve 3. taksit" -> "birinci , ikinci ve üçüncü taksit"
        "1.sırada" -> "birinci sırada"
        "XX. yüzyıl", "II. Mehmet" -> "yirminci yüzyıl", "ikinci Mehmet"
        "saat 17.30" -> "saat on yedi otuz" (without "saat", "17.30" is a decimal)
        "saatte 330 km/sa" -> "saatte üç yüz otuz kilometre" (the text already says "saatte")
        "kodunuz 482913" -> "kodunuz dört sekiz iki dokuz bir üç"

    A number with a dot is an ordinal only before a word; at the end of a sentence ("Sırada 5.") it stays a number
    and a full stop. In lower-cased text a sentence end cannot be told from a following word, so only known nouns
    ("taksit", "sıra", "kat" ..., data/ordinals/ordinal_nouns.tsv) are accepted there.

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

        space = pynini.cross(pynini.closure(NEMO_SPACE, 1), " ")
        punctuation = pynini.closure(pynini.union(",", ".", "?", "!", ";", ":"), 0, 1)

        def word(first_letters):
            return first_letters + pynini.closure(NEMO_NOT_SPACE)

        def word_list(words):
            return pynini.union(*words)

        # ordinals
        nouns = [row[0] for row in load_labels(get_abs_path("data/ordinals/ordinal_nouns.tsv"))]
        noun = word_list(capitalized(nouns)) + pynini.closure(word_list(list(surface_forms())), 0, 1) + punctuation
        following = noun if input_case == "lower_cased" else noun | word(TR_LOWER)
        ordinal_dot = composed["ordinal_dot"]
        item_separator = (
            pynini.closure(pynini.cross(",", " ,"), 0, 1) + space + pynini.closure(word_list(CONNECTORS) + space, 0, 1)
        )
        ordinals = ordinal_dot + pynini.closure(item_separator + ordinal_dot) + space + following
        ordinals |= ordinal_dot + pynutil.insert(" ") + word(TR_LOWER)  # "1.sırada"
        ordinals |= composed["ordinal_roman"] + space + word(TR_ALPHA)  # "XX. yüzyıl", "II. Mehmet"

        # times and speeds
        clock = word_list(capitalized(["saat"])) + space + composed["time_in_context"]
        speed = word_list(capitalized(["saatte"])) + space + composed["speed_after_per_word"]

        # codes: four to eight digits read one by one, a suffix on the last one ("218456'dır" -> "... altıdır")
        code = (NEMO_DIGIT**4 + pynini.closure(NEMO_DIGIT, 0, 4)) @ cardinal.digits
        codes = word_list(capitalized(CODE_WORDS)) + space + (code | attach_suffix(code))

        self.graph = (ordinals | clock | speed | codes).optimize()
        self.fst = name_tokens(self.graph).optimize()
