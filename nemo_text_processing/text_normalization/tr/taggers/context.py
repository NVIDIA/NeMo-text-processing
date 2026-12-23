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
from pynini.lib import pynutil

from nemo_text_processing.text_normalization.en.graph_utils import NEMO_DIGIT, NEMO_NOT_SPACE, NEMO_SPACE, GraphFst
from nemo_text_processing.text_normalization.en.utils import load_labels
from nemo_text_processing.text_normalization.tr.graph_utils import (
    APOSTROPHE,
    SUFFIX,
    TR_ALPHA,
    TR_LOWER,
    TR_UPPER,
    attach_suffix,
    capitalized,
    name_tokens,
)
from nemo_text_processing.text_normalization.tr.inflection import surface_forms
from nemo_text_processing.text_normalization.tr.utils import get_abs_path

# Words that join list items: "1., 2. ve 3. taksit"
CONNECTORS = ["ve", "veya", "ile", "ya", "da"]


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
        "T.C. Sağlık Bakanlığı" -> "Türkiye Cumhuriyeti Sağlık Bakanlığı" (elsewhere "T.C." is the identity number,
            "T.C. Kimlik No", and the whitelist reads it "te ce")
        "MÖ 3000-1200", "MS 5. yüzyıl" -> "milattan önce üç bin ile bin iki yüz", "milattan sonra beşinci yüzyıl"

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
        optional_space = pynini.closure(pynutil.delete(NEMO_SPACE), 0, 1)
        dash = pynini.cross(pynini.union("-", "–"), NEMO_SPACE + "ile" + NEMO_SPACE)
        to = optional_space + dash + optional_space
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

        word_end = pynini.closure(TR_ALPHA) + punctuation

        # "T.C." before the name of an institution: up to five capitalised words, then "Bakanlığı", "Bankası" ...;
        # lower-cased text does not show where a name starts
        letters = pynini.closure(TR_ALPHA)
        names = [row[0] for row in load_labels(get_abs_path("data/context/institution_words.tsv"))]
        names += [name.replace("i", "İ").upper() for name in names]
        identity_number = word_list(["Kimli", "KİMLİ"]) + letters | word_list(["No", "NO"])
        name_word = pynini.difference(
            TR_UPPER + letters, identity_number | word_list(["İle", "İLE", "Ve", "VE", "Veya", "VEYA"])
        )
        name = pynini.closure(
            name_word + space + pynini.closure((name_word | word_list(["ve", "VE"])) + space, 0, 4), 0, 1
        )
        institution = pynini.cross("T.C.", "Türkiye Cumhuriyeti") + space + name
        institution += word_list(names) + letters + pynini.closure(APOSTROPHE + SUFFIX, 0, 1) + punctuation

        # eras, only with a sign that the number is a year or a century: "MÖ" can be a person's initials ("MÖ 34
        # yaşında") and "MS" a product or a disease ("MS 365", "MS 20-40 yaş arası")
        nonzero = NEMO_DIGIT - "0"
        year = nonzero + pynini.closure(NEMO_DIGIT, 0, 4) | nonzero + "." + NEMO_DIGIT**3
        long_year = nonzero + pynini.closure(NEMO_DIGIT, 2, 4) | nonzero + "." + NEMO_DIGIT**3
        long_year = pynini.difference(long_year, pynini.union("19", "20") + NEMO_DIGIT**2 | "365")
        locative = APOSTROPHE + pynini.union("da", "de", "ta", "te")

        def read(written):
            return pynini.compose(written, composed["cardinal"])

        ordinal = ordinal_dot | composed["ordinal_roman"]
        century = pynini.closure(read(NEMO_DIGIT ** (1, 2)) + to, 0, 1) + ordinal
        century += pynini.closure(item_separator + ordinal) + space
        century += word_list(["yüzyıl", "binyıl", "asır", "asr"]) + word_end
        in_year = read(year) + pynini.closure(to + read(year), 0, 1) + space
        in_year += word_list(["yılında", "yılından", "yılına", "yılının", "yıllar"]) + word_end
        before, after = ("mö", "ms") if input_case == "lower_cased" else ("MÖ", "MS")
        before = pynini.cross(before, "milattan önce") + space
        after = pynini.cross(after, "milattan sonra") + space
        any_ending = pynini.closure(APOSTROPHE + SUFFIX, 0, 1)
        era = (before | after) + (century | in_year | read(long_year + locative))
        era |= before + read(long_year) + to + read(long_year + any_ending)
        era |= before + read(year) + to + after + read(year + any_ending)  # "MÖ 27 - MS 14"
        era |= before + ordinal + item_separator + after + century  # "MÖ 1. ve MS 2. yüzyıllar"

        self.graph = (ordinals | clock | speed | codes | institution | era).optimize()
        self.fst = name_tokens(self.graph).optimize()
