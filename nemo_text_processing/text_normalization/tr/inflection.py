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

"""
Suffixes written after a number, a currency code or a month name, re-built for the word that is read.

Turkish writes a suffix after an apostrophe: "4'e", "100 TL'ye", "%2,5'luk", "31 Aralık'a". The writer chooses the
suffix for what they have in mind ("TL" read as letters, "2,5" as "iki buçuk") and sometimes misspells it ("4'de"),
so copying it after the spoken word gives non-words ("liraye", "beşluk", "aralıka", "dörtde").

The words a suffix can land on are a closed set: number words, currency names, month names and "buçuk". For each of
them, every surface form of the common suffixes is mapped to the form that word takes (vowel harmony, d/t and c/ç
assimilation, buffer consonants y/n/s/ş, and softening: "dört" -> "dördü", "aralık" -> "aralığa"). A suffix that is
not in the table is copied as written, at a higher cost.
"""

import re
from functools import lru_cache

import pynini
from pynini.lib import pynutil

from nemo_text_processing.text_normalization.en.graph_utils import NEMO_CHAR, NEMO_SIGMA, NEMO_SPACE
from nemo_text_processing.text_normalization.en.utils import load_labels
from nemo_text_processing.text_normalization.tr.graph_utils import SUFFIX
from nemo_text_processing.text_normalization.tr.utils import get_abs_path

VOWELS = "aeıioöuüâîû"
BACK_VOWELS = "aıouâû"
ROUNDED_VOWELS = "ouöüû"
VOICELESS = "fstkçşhp"

# Final consonants that soften before a vowel in these words ("dört" -> "dördü", "ocak" -> "ocağa").
SOFTENING = {"dört": "dörd", "ocak": "ocağ", "aralık": "aralığ", "buçuk": "buçuğ"}
# Words that take front suffixes although their last vowel is back ("saate", "kilovatsaati").
FRONT_HARMONY = ("saat",)

# Common suffixes after numbers, currencies and months, in archiphoneme notation:
# A = a/e, I = ı/i/u/ü, D = d/t, C = c/ç, (y)(n)(s)(ş) = buffer consonant after a vowel.
# Two suffixes can share a surface form: the bare "ü" is an accusative or a possessive. The order below decides which
# one a written form is read as; after a consonant both give the same word ("dört" + "ü" -> "dördü").
SUFFIXES = [
    "(y)I", "(y)A", "DA", "DAn", "(n)In", "(y)lA",
    "(s)I", "(s)InI", "(s)InA", "(s)InDA", "(s)InDAn", "(s)InIn", "(s)I(y)lA",
    "lI", "lIk", "lIk(y)A", "lIk(y)I", "lIkDA", "lIkDAn", "lIk(s)I", "lIk(y)lA",
    "sIz", "lAr", "lArI", "lArA", "lArDA", "lArDAn", "lArIn", "lArDAki", "DAki",
    "CA", "DIr", "(y)DI", "(y)mIş", "(y)sA", "(ş)Ar",
]  # fmt: skip

MARK = "|"  # stands for the apostrophe between the spoken word and the suffix while the suffix is rebuilt


def _last_vowel(text: str) -> str:
    if text.endswith(FRONT_HARMONY):
        return "e"
    for char in reversed(text):
        if char in VOWELS:
            return char
    return "e"


def inflect_word(word: str, suffix: str) -> str:
    """
    Attaches a suffix given in archiphoneme notation to a word, e.g.
        inflect_word("lira", "(y)A") -> "liraya", inflect_word("dört", "(y)I") -> "dördü",
        inflect_word("buçuk", "lIk") -> "buçukluk", inflect_word("aralık", "(y)A") -> "aralığa"
    """
    out = word
    soft_k = False  # the "k" of -lIk softens before a vowel: "liralığı"
    for match in re.finditer(r"\(([ynsş])\)|[AIDC]|[^AIDC()]", suffix):
        token = match.group(0)
        if match.group(1):
            if out[-1] in VOWELS:
                out += match.group(1)
            continue
        if token == "A":
            char = "a" if _last_vowel(out) in BACK_VOWELS else "e"
        elif token == "I":
            last = _last_vowel(out)
            back, rounded = last in BACK_VOWELS, last in ROUNDED_VOWELS
            char = {(True, False): "ı", (False, False): "i", (True, True): "u", (False, True): "ü"}[(back, rounded)]
        elif token == "D":
            char = "t" if out[-1] in VOICELESS else "d"
        elif token == "C":
            char = "ç" if out[-1] in VOICELESS else "c"
        else:
            char = token
        if char in VOWELS:
            if out == word and word in SOFTENING:
                out = SOFTENING[word]
            elif soft_k and out.endswith("k"):
                out = out[:-1] + "ğ"
        out += char
        soft_k = char == "k" and len(out) >= 3 and out[-3] == "l" and out[-2] in "ıiuü"
    return out


@lru_cache(maxsize=None)
def surface_forms() -> dict:
    """Every way each suffix is written, after any vowel and any final consonant: surface -> archiphoneme form."""
    stems = [f"k{v}{end}" for v in "aeıioöuü" for end in ("", "n", "t")]
    forms = {}
    for suffix in SUFFIXES:
        for stem in stems:
            surface = inflect_word(stem, suffix)[len(stem) :]
            forms.setdefault(surface, suffix)
    upper = {s.replace("i", "İ").replace("ı", "I").upper(): a for s, a in forms.items()}
    return {**forms, **upper}


def number_words() -> list:
    """The words a spoken number can end in: "sıfır", "bir" to "dokuz", "on" to "doksan", "yüz", "bin" and up."""
    words = {"sıfır", "yüz", "bin", "milyon", "milyar", "trilyon", "katrilyon"}
    for name in ("digit", "tens"):
        words |= {row[1] for row in load_labels(get_abs_path(f"data/number/{name}.tsv"))}
    return sorted(words)


def ordinal_word(word: str) -> str:
    """The ordinal of a number word, -(I)ncI: "bir" -> "birinci", "altı" -> "altıncı", "dört" -> "dördüncü"."""
    return inflect_word(word, "ncI" if word[-1] in VOWELS else "IncI")


def locative_word(word: str) -> str:
    """The locative of a number word, -DA: "iki" -> "ikide", "dört" -> "dörtte", "yüz" -> "yüzde"."""
    return inflect_word(word, "DA")


def inflect_last_number_word(inflect) -> 'pynini.FstLike':
    """
    Maps a spoken number to the same words with the last one inflected by inflect, e.g. with ordinal_word:
        "yirmi bir" -> "yirmi birinci"
    """
    table = pynini.string_map([(word, inflect(word)) for word in number_words()])
    return pynini.union(table, NEMO_SIGMA + NEMO_SPACE + table).optimize()


def _target_words() -> list:
    """The closed set of words a written suffix can land on."""
    words = set(number_words()) | {"buçuk"}
    words |= {row[1] for row in load_labels(get_abs_path("data/dates/months.tsv"))}
    for _, major, minor in load_labels(get_abs_path("data/money/currency.tsv")):
        words |= {major, minor}
    words |= {row[1].split()[-1] for row in load_labels(get_abs_path("data/measures/units.tsv"))}
    return sorted(words)


@lru_cache(maxsize=None)
def get_suffix_rewrite() -> 'pynini.FstLike':
    """
    Maps "<spoken words>|<written suffix>" to the spoken words with the suffix rebuilt for the last word; a suffix
    not in the table is copied as written at cost 1.
    """
    forms = surface_forms()
    pairs = [
        (f"{word}{MARK}{surface}", inflect_word(word, suffix))
        for word in _target_words()
        for surface, suffix in forms.items()
    ]
    table = pynini.string_map(pairs)
    no_mark = pynini.closure(pynini.difference(NEMO_CHAR, MARK))
    known = table | no_mark + NEMO_SPACE + table
    # an unknown suffix is copied as written; the words in SOFTENING still soften before it
    soften = pynini.union(*[pynini.cross(word, soft) for word, soft in SOFTENING.items()])
    copied = no_mark + pynutil.delete(MARK) + SUFFIX
    copied @= pynini.cdrewrite(soften, "", pynini.union(*VOWELS), pynini.closure(NEMO_CHAR))
    return (known | pynutil.add_weight(copied, 1.0)).optimize()
