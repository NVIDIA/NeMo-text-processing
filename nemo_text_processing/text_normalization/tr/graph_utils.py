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

from nemo_text_processing.text_normalization.en.graph_utils import NEMO_DIGIT, NEMO_SIGMA

LOWER_LETTERS = "abcçdefgğhıijklmnoöprsştuüvyzâîûqwx"
UPPER_LETTERS = "ABCÇDEFGĞHIİJKLMNOÖPRSŞTUÜVYZÂÎÛQWX"  # same order: "ı" <-> "I", "i" <-> "İ"
TR_LOWER = pynini.union(*LOWER_LETTERS).optimize()
TR_UPPER = pynini.union(*UPPER_LETTERS).optimize()
TR_ALPHA = pynini.union(TR_LOWER, TR_UPPER).optimize()
# Lower-cases the first letter: "Ocak" -> "ocak", "İzmir" -> "izmir"
LOWER_FIRST = (pynini.string_map(list(zip(UPPER_LETTERS, LOWER_LETTERS))) + NEMO_SIGMA).optimize()
_TO_UPPER = dict(zip(LOWER_LETTERS, UPPER_LETTERS))


def capitalized(words: list) -> list:
    """
    The words, and the lower-case ones also with a Turkish upper-case first letter (str.upper() gives "I" for "i"):
        ["saat", "ilçe", "PIN"] -> ["saat", "ilçe", "PIN", "Saat", "İlçe"]
    """
    return words + [_TO_UPPER[w[0]] + w[1:] for w in words if w[0] in _TO_UPPER]


# Turkish groups thousands with a dot: "1.250.000"
THOUSANDS_SEPARATOR = "."


def filter_thousands(fst: "pynini.FstLike") -> "pynini.FstLike":
    """
    Accepts a plain digit string, or one grouped in threes with dots, removes the dots and composes the result
    onto fst:
        "1250" -> "1250", "1.250.000" -> "1250000"

    Args:
        fst: an fst over digit strings

    Returns:
        fst: the composition
    """
    up_to_three_digits = pynini.closure(NEMO_DIGIT, 1, 3) - pynini.union("0", "00", "000")
    grouped = up_to_three_digits + pynini.closure(pynutil.delete(THOUSANDS_SEPARATOR) + NEMO_DIGIT**3, 1)
    return (pynini.closure(NEMO_DIGIT, 1) | grouped) @ fst


def lower_or_capitalized(words: "pynini.FstLike") -> "pynini.FstLike":
    """
    Accepts lower-case words as they are and with an upper-case first letter, and outputs them lower-case:
        "ocak" -> "ocak", "Ocak" -> "ocak"
    """
    return (words | LOWER_FIRST @ words).optimize()


# Turkish separates a case or possessive suffix from a numeral with an apostrophe: "4'e", "2024'te", "10:30'da".
APOSTROPHE = pynini.union("'", "’", "‘", "´")
SUFFIX = pynini.closure(TR_ALPHA, 1).optimize()


def attach_suffix(graph: "pynini.FstLike", suffixes: list = None) -> "pynini.FstLike":
    """
    Appends the suffix written after an apostrophe to the spoken form, rebuilt for its last word, e.g.
        "4'e" -> "dörde", "1990'lı" -> "bin dokuz yüz doksanlı", "4'de" -> "dörtte", "100 TL'ye" -> "yüz liraya"
    See inflection.py.

    Args:
        graph: an fst whose output is spoken words
        suffixes: if given, only these suffixes (archiphoneme notation, e.g. ["DA", "(y)A"]) are accepted

    Returns:
        an fst that accepts the input of graph followed by an apostrophe and a suffix
    """
    from nemo_text_processing.text_normalization.tr.inflection import MARK, get_suffix_rewrite, surface_forms

    written = SUFFIX
    if suffixes is not None:
        written = pynini.union(*[s for s, a in surface_forms().items() if a in suffixes])
    return ((graph + pynini.cross(APOSTROPHE, MARK) + written) @ get_suffix_rewrite()).optimize()


def name_tokens(graph: "pynini.FstLike") -> "pynini.FstLike":
    """
    Wraps a reading of one or more words as a name token: "3-5" -> name: "üç ile beş".

    The words keep plain spaces, not the non-breaking spaces of convert_space: Sparrowhawk prints a name token as it
    is, so a non-breaking space would stay in its output. VerbalizeFinalFst verbalizes such names.
    """
    return pynutil.insert('name: "') + graph + pynutil.insert('"')
