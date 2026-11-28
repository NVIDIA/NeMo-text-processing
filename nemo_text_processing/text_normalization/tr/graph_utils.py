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

from nemo_text_processing.text_normalization.en.graph_utils import NEMO_SIGMA

TR_LOWER = pynini.union(*"abcçdefgğhıijklmnoöprsştuüvyzâîûqwx").optimize()
TR_UPPER = pynini.union(*"ABCÇDEFGĞHIİJKLMNOÖPRSŞTUÜVYZÂÎÛQWX").optimize()
TR_ALPHA = pynini.union(TR_LOWER, TR_UPPER).optimize()
TR_VOWEL = pynini.union(*"aeıioöuüâîû").optimize()

# Turkish separates a case or possessive suffix from a numeral with an apostrophe: "4'e", "2024'te", "10:30'da".
APOSTROPHE = pynini.union("'", "’")
SUFFIX = pynini.closure(TR_LOWER, 1).optimize()

# "dört" is the only number word whose final consonant softens before a vowel: "4'e" -> "dörde", "4'ü" -> "dördü".
SOFTEN_DORT = pynini.cdrewrite(pynini.cross("dört", "dörd"), "", TR_VOWEL, NEMO_SIGMA).optimize()


def attach_suffix(graph: "pynini.FstLike") -> "pynini.FstLike":
    """
    Appends the suffix written after an apostrophe to the spoken form of a number, e.g.
        "4'e" -> "dörde", "1990'da" -> "bin dokuz yüz doksanda", "3,5'e" -> "üç virgül beşe"

    The written suffix already agrees with how the number is read (vowel harmony and voicing follow the spoken
    number), so it is copied as written; only "dört" changes its final consonant.

    Args:
        graph: an fst whose output is the spoken form of a number

    Returns:
        an fst that accepts the input of graph followed by an apostrophe and a suffix
    """
    return ((graph + pynutil.delete(APOSTROPHE) + SUFFIX) @ SOFTEN_DORT).optimize()
