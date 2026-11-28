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

from nemo_text_processing.text_normalization.tr.inflection import MARK, get_suffix_rewrite

TR_LOWER = pynini.union(*"abcçdefgğhıijklmnoöprsştuüvyzâîûqwx").optimize()
TR_UPPER = pynini.union(*"ABCÇDEFGĞHIİJKLMNOÖPRSŞTUÜVYZÂÎÛQWX").optimize()
TR_ALPHA = pynini.union(TR_LOWER, TR_UPPER).optimize()

# Turkish separates a case or possessive suffix from a numeral with an apostrophe: "4'e", "2024'te", "10:30'da".
APOSTROPHE = pynini.union("'", "’", "‘", "´")
SUFFIX = pynini.closure(TR_ALPHA, 1).optimize()


def attach_suffix(graph: "pynini.FstLike") -> "pynini.FstLike":
    """
    Appends the suffix written after an apostrophe to the spoken form, rebuilt for its last word, e.g.
        "4'e" -> "dörde", "1990'lı" -> "bin dokuz yüz doksanlı", "4'de" -> "dörtte", "100 TL'ye" -> "yüz liraya"
    See inflection.py.

    Args:
        graph: an fst whose output is spoken words

    Returns:
        an fst that accepts the input of graph followed by an apostrophe and a suffix
    """
    return ((graph + pynini.cross(APOSTROPHE, MARK) + SUFFIX) @ get_suffix_rewrite()).optimize()
