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

import os

import pynini
from pynini.lib import pynutil

from nemo_text_processing.text_normalization.en.graph_utils import (
    NEMO_DIGIT,
    NEMO_NOT_SPACE,
    NEMO_WHITE_SPACE,
    GraphFst,
    delete_extra_space,
    delete_space,
    generator_main,
)
from nemo_text_processing.text_normalization.en.taggers.punctuation import PunctuationFst
from nemo_text_processing.text_normalization.tr.graph_utils import APOSTROPHE, TR_ALPHA, TR_LOWER, attach_suffix
from nemo_text_processing.text_normalization.tr.inflection import surface_forms
from nemo_text_processing.text_normalization.tr.taggers.cardinal import CardinalFst
from nemo_text_processing.text_normalization.tr.taggers.date import DateFst
from nemo_text_processing.text_normalization.tr.taggers.decimal import DecimalFst
from nemo_text_processing.text_normalization.tr.taggers.fraction import FractionFst
from nemo_text_processing.text_normalization.tr.taggers.measure import MeasureFst
from nemo_text_processing.text_normalization.tr.taggers.money import MoneyFst
from nemo_text_processing.text_normalization.tr.taggers.ordinal import OrdinalFst
from nemo_text_processing.text_normalization.tr.taggers.telephone import TelephoneFst
from nemo_text_processing.text_normalization.tr.taggers.time import TimeFst
from nemo_text_processing.text_normalization.tr.taggers.whitelist import WhiteListFst
from nemo_text_processing.text_normalization.tr.taggers.word import WordFst
from nemo_text_processing.text_normalization.tr.utils import get_abs_path
from nemo_text_processing.utils.logging import logger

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
    "PIN",
    "pin",
    "OTP",
]
# Words that join list items: "1., 2. ve 3. taksit"
CONNECTORS = ["ve", "veya", "ile", "ya", "da"]
TIME_WORDS = ["saat", "Saat", "SAAT"]


class ClassifyFst(GraphFst):
    """
    Final class that composes all other classification grammars. This class can process an entire sentence.
    For deployment, this grammar will be compiled and exported to OpenFst Finite State Archive (FAR) File.
    More details to deployment at NeMo/tools/text_processing_deployment.

    Besides the single-token classes, a few patterns look at the neighbouring token:
        "5. sırada", "1., 2. ve 3. taksit" -> ordinals (a number with a dot before a noun)
        "saat 17.30" -> time (otherwise "17.30" is a decimal)
        "09.00-17.30", "2025-2026", "%10-20" -> ranges read with "ile"
        "kodunuz 482913" -> the code read digit by digit

    Args:
        input_case: accepting either "lower_cased" or "cased" input.
        deterministic: if True will provide a single transduction option,
            for False multiple options (used for audio-based normalization)
        cache_dir: path to a dir with .far grammar file. Set to None to avoid using cache.
        overwrite_cache: set to True to overwrite .far files
        whitelist: path to a file with whitelist replacements
    """

    def __init__(
        self,
        input_case: str,
        deterministic: bool = True,
        cache_dir: str = None,
        overwrite_cache: bool = False,
        whitelist: str = None,
    ):
        super().__init__(name="tokenize_and_classify", kind="classify", deterministic=deterministic)
        far_file = None
        if cache_dir is not None and cache_dir != "None":
            os.makedirs(cache_dir, exist_ok=True)
            whitelist_file = os.path.basename(whitelist) if whitelist else ""
            far_file = os.path.join(
                cache_dir,
                f"_{input_case}_tr_tn_{deterministic}_deterministic{whitelist_file}.far",
            )
        if not overwrite_cache and far_file and os.path.exists(far_file):
            self.fst = pynini.Far(far_file, mode="r")["tokenize_and_classify"]
            logger.info(f"ClassifyFst.fst was restored from {far_file}.")
        else:
            logger.info("Creating ClassifyFst grammars. This might take some time...")

            self.cardinal = CardinalFst(deterministic=deterministic)
            self.ordinal = OrdinalFst(cardinal=self.cardinal, deterministic=deterministic)
            self.decimal = DecimalFst(cardinal=self.cardinal, deterministic=deterministic)
            self.measure = MeasureFst(cardinal=self.cardinal, decimal=self.decimal, deterministic=deterministic)
            self.date = DateFst(cardinal=self.cardinal, deterministic=deterministic)
            self.time = TimeFst(cardinal=self.cardinal, deterministic=deterministic)
            self.money = MoneyFst(cardinal=self.cardinal, deterministic=deterministic)
            self.telephone = TelephoneFst(cardinal=self.cardinal, deterministic=deterministic)
            self.fraction = FractionFst(cardinal=self.cardinal, deterministic=deterministic)
            self.whitelist = WhiteListFst(input_case=input_case, deterministic=deterministic, input_file=whitelist)
            self.word = WordFst(deterministic=deterministic)
            punct_graph = PunctuationFst(deterministic=deterministic).fst

            classify = (
                pynutil.add_weight(self.whitelist.fst, 1.01)
                | pynutil.add_weight(self.time.fst, 1.09)
                | pynutil.add_weight(self.date.fst, 1.09)
                | pynutil.add_weight(self.money.fst, 1.09)
                | pynutil.add_weight(self.measure.fst, 1.09)
                | pynutil.add_weight(self.telephone.fst, 1.09)
                | pynutil.add_weight(self.fraction.fst, 1.1)
                | pynutil.add_weight(self.decimal.fst, 1.1)
                | pynutil.add_weight(self.ordinal.fst, 1.1)
                | pynutil.add_weight(self.cardinal.fst, 1.1)
                | pynutil.add_weight(self.word.fst, 200)
            )
            punct = pynutil.insert("tokens { ") + pynutil.add_weight(punct_graph, weight=2.1) + pynutil.insert(" }")
            punct = pynini.closure(
                pynini.compose(pynini.closure(NEMO_WHITE_SPACE, 1), delete_extra_space)
                | (pynutil.insert(" ") + punct),
                1,
            )
            token = pynutil.insert("tokens { ") + classify + pynutil.insert(" }")
            token |= self._context_patterns(input_case)

            token_plus_punct = (
                pynini.closure(punct + pynutil.insert(" ")) + token + pynini.closure(pynutil.insert(" ") + punct)
            )

            graph = token_plus_punct + pynini.closure(
                (
                    pynini.compose(pynini.closure(NEMO_WHITE_SPACE, 1), delete_extra_space)
                    | (pynutil.insert(" ") + punct + pynutil.insert(" "))
                )
                + token_plus_punct
            )

            graph = delete_space + graph + delete_space
            graph |= punct

            self.fst = graph.optimize()

            if far_file:
                generator_main(far_file, {"tokenize_and_classify": self.fst})
                logger.info(f"ClassifyFst grammars are saved to {far_file}.")

    def _context_patterns(self, input_case: str) -> 'pynini.FstLike':
        """Patterns of two or more tokens; each emits the tokens it covers."""

        def tok(graph, weight):
            return pynutil.insert("tokens { ") + pynutil.add_weight(graph, weight) + pynutil.insert(" }")

        def words(word_list):
            return tok(pynini.compose(pynini.union(*word_list), self.word.fst), 200)

        space = pynutil.delete(pynini.closure(NEMO_WHITE_SPACE, 1)) + pynutil.insert(" ")
        dash = (
            pynini.closure(pynutil.delete(" "), 0, 1)
            + pynutil.delete(pynini.union("-", "–"))
            + pynini.closure(pynutil.delete(" "), 0, 1)
        )
        ile = pynutil.insert(" tokens { name: \"ile\" } ")

        # ordinals: a number with a dot before a noun; in lower-cased text, where a sentence end cannot be told
        # from a following word, only before known nouns ("taksit", "sıra", "kat" ...)
        nouns = [line.strip() for line in open(get_abs_path("data/ordinals/ordinal_nouns.tsv"), encoding="utf-8")]
        noun_forms = pynini.union(*nouns, *[n[0].upper() + n[1:] for n in nouns])
        noun_forms += pynini.closure(pynini.union(*surface_forms().keys()), 0, 1)
        noun = pynini.compose(noun_forms + pynini.closure(pynini.union(",", ".", "?", "!"), 0, 1), self.word.fst)
        following = noun
        if input_case != "lower_cased":
            following |= pynini.compose(TR_LOWER + pynini.closure(NEMO_NOT_SPACE), self.word.fst)
        ordinal_dot = tok(self.ordinal.fst_dot, 1.1)
        comma = pynini.cross(",", " tokens { name: \",\" }")
        item_separator = pynini.closure(comma, 0, 1) + space + pynini.closure(words(CONNECTORS) + space, 0, 1)
        ordinals = ordinal_dot + pynini.closure(item_separator + ordinal_dot) + space + tok(following, 200)
        # "1.sırada": written without the space
        # (cheaper than the word alone, which would otherwise swallow "1.sırada" as one token)
        glued_word = pynini.compose(TR_LOWER + pynini.closure(NEMO_NOT_SPACE), self.word.fst)
        ordinals |= ordinal_dot + pynutil.insert(" ") + tok(glued_word, 1.0)
        # "XX. yüzyıl", "II. Mehmet"
        any_word = pynini.compose(TR_ALPHA + pynini.closure(NEMO_NOT_SPACE), self.word.fst)
        ordinals |= tok(self.ordinal.fst_roman_dot, 1.1) + space + tok(any_word, 200)

        # "saat 17.30"
        time_in_context = self.time.add_tokens(self.time.dot_in_context | self.time.colon)
        clock = words(TIME_WORDS) + space + tok(time_in_context, 1.0)

        # ranges
        time_any = tok(self.time.fst, 1.09) | tok(time_in_context, 1.09)
        # four-digit numbers on both sides: years ("1914-1918"), also before Christ ("MÖ 3000-1200")
        year = self.cardinal.add_tokens(
            pynutil.insert("integer: \"")
            + (((NEMO_DIGIT - "0") + NEMO_DIGIT**3) @ self.cardinal.graph)
            + pynutil.insert("\"")
        )
        cardinal, decimal, measure = (
            tok(self.cardinal.fst, 1.1),
            tok(self.decimal.fst, 1.1),
            tok(self.measure.fst, 1.09),
        )
        ranges = (
            time_any + dash + ile + time_any
            | tok(year, 1.1) + dash + ile + tok(year, 1.1)
            | measure + dash + ile + (measure | cardinal | decimal)
            | (cardinal | decimal) + dash + ile + measure
            | decimal + dash + ile + (decimal | cardinal)
            | cardinal + dash + ile + decimal
            | cardinal + dash + ile + tok(self.date.fst, 1.09)  # "23-25 Aralık"
            | tok(self.date.fst, 1.09) + dash + ile + tok(self.date.fst, 1.09)  # "12 Nisan - 30 Haziran 2024"
        )
        # "saatte 330 km/sa": the text already says "saatte"
        ranges |= words(["saatte", "Saatte"]) + space + tok(self.measure.fst_speed_after_per_word, 1.0)
        # small numbers: "3-5 iş günü" is a range (a < b), "11-9" and "6-6'ya" are scores (a >= b)
        written_suffix = pynini.closure(APOSTROPHE + pynini.closure(TR_ALPHA, 1), 0, 1)
        less, not_less = number_pairs()
        ranges |= pynini.compose(less + written_suffix, cardinal + dash + ile + cardinal)
        ranges |= pynini.compose(not_less + written_suffix, cardinal + dash + pynutil.insert(" ") + cardinal)

        # ratios: "3:2" -> "üçe iki"
        to_dative = pynini.compose(
            ((NEMO_DIGIT - "0") + pynini.closure(NEMO_DIGIT, 0, 1)) + pynini.cross(":", "'e"),
            attach_suffix(self.cardinal.graph),
        )
        ratio = to_dative + pynutil.insert(" ") + ((NEMO_DIGIT - "0") @ self.cardinal.graph)
        ratios = tok(self.cardinal.add_tokens(pynutil.insert("integer: \"") + ratio + pynutil.insert("\"")), 1.1)

        # versions: "3.12.1" -> "üç nokta on iki nokta bir" (not dates, not thousand groups)
        part = (NEMO_DIGIT - "0") + pynini.closure(NEMO_DIGIT) | "0"
        thousands = pynini.closure(NEMO_DIGIT, 1, 3) + pynini.closure("." + NEMO_DIGIT**3, 1)
        version_written = pynini.difference(part + pynini.closure("." + part, 2), thousands)
        version = pynini.compose(
            version_written,
            (part @ self.cardinal.graph)
            + pynini.closure(pynini.cross(".", " nokta ") + (part @ self.cardinal.graph), 2),
        )
        versions = tok(self.cardinal.add_tokens(pynutil.insert("integer: \"") + version + pynutil.insert("\"")), 1.1)

        # codes
        code_digits = (NEMO_DIGIT**4 + pynini.closure(NEMO_DIGIT, 0, 4)) @ self.cardinal.digits
        code_digits |= attach_suffix(code_digits)  # "kodunuz 218456'dır" -> "... beş altıdır"
        code = self.cardinal.add_tokens(pynutil.insert("integer: \"") + code_digits + pynutil.insert("\""))
        code_words = CODE_WORDS + [w[0].upper() + w[1:] for w in CODE_WORDS if w[0].islower()]
        codes = words(code_words) + space + tok(code, 1.0)

        return (ordinals | clock | ranges | ratios | versions | codes).optimize()


def number_pairs():
    """
    Acceptors over "a-b" for numbers of up to three digits: (a < b, a >= b). An fst cannot compare two numbers in
    general, but up to three digits the pairs can be enumerated by length and first differing digit.
    """
    digit = [str(d) for d in range(10)]
    separator = pynini.closure(" ", 0, 1) + pynini.union("-", "–") + pynini.closure(" ", 0, 1)

    def digits(n):  # exactly n digits; note that fst ** 0 is an unbounded closure in pynini
        return NEMO_DIGIT**n if n > 0 else pynini.accep("")

    def number(n):
        return (NEMO_DIGIT - "0") + digits(n - 1)

    less, more, equal = [], [], []
    # zero on either side is a score: "3-0", "2-0'lık", "0-3 yenildi", "0-0"
    more.append(pynini.union("0") + separator + pynini.union(*[number(n) for n in range(1, 4)], "0"))
    more.append(pynini.union(*[number(n) for n in range(1, 4)]) + separator + "0")
    for na in range(1, 4):
        for nb in range(1, 4):
            if na < nb:
                less.append(number(na) + separator + number(nb))
            elif na > nb:
                more.append(number(na) + separator + number(nb))
    for n in range(1, 4):
        for k in range(n):  # length of the shared prefix
            prefixes = [""] if k == 0 else [str(p) for p in range(10 ** (k - 1), 10**k)]
            rest = digits(n - k - 1)
            for p in prefixes:
                for d1 in digit:
                    for d2 in digit:
                        if k == 0 and "0" in (d1, d2) or d1 == d2:
                            continue
                        branch = p + d1 + rest + separator + p + d2 + rest
                        (less if d1 < d2 else more).append(branch)
        equal += [str(x) + separator + str(x) for x in range(10 ** (n - 1), 10**n)]
    return pynini.union(*less).optimize(), pynini.union(*more, *equal).optimize()
