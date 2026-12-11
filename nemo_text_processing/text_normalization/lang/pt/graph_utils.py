# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use it except in compliance with the License.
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
Portuguese (PT) text normalization graph utilities.

Builds on base.graph_utils. Provides the PT variants of NEMO_NOT_QUOTE, delete_extra_space and
delete_preserve_order (which deletes only preserve_order), and PT-specific helpers
(filter_cardinal_punctuation, shift_cardinal_gender_pt).
"""

import pynini
from pynini.lib import pynutil

from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_CHAR,
    NEMO_DIGIT,
    NEMO_SIGMA,
    NEMO_SPACE,
    NEMO_WHITE_SPACE,
)

# ---- Character/digit symbols (same semantics as EN) ----
NEMO_NOT_QUOTE = pynini.difference(NEMO_CHAR, pynini.accep('"')).optimize()


delete_extra_space = pynini.cross(pynini.closure(NEMO_WHITE_SPACE, 1), " ").optimize()

delete_preserve_order = pynini.closure(pynutil.delete(" preserve_order: true"))


# ---- PT-specific (Brazilian: 1.000.000 or 1 000 000) ----
cardinal_separator = pynini.string_map([".", " "])


def filter_cardinal_punctuation(fst: "pynini.FstLike") -> "pynini.FstLike":
    """
    Parse digit groups separated by cardinal_separator (e.g. 1.000.000) then apply fst.

    Args:
        fst: FST that maps digit string to verbalized cardinal.

    Returns:
        Composed FST that accepts digit strings with optional thousand separators.
    """
    exactly_three = NEMO_DIGIT**3
    up_to_three = pynini.closure(NEMO_DIGIT, 1, 3)
    cardinal_string = pynini.closure(NEMO_DIGIT, 1)
    cardinal_string |= (
        up_to_three
        + pynutil.delete(cardinal_separator)
        + pynini.closure(exactly_three + pynutil.delete(cardinal_separator))
        + exactly_three
    )
    return cardinal_string @ fst


def shift_cardinal_gender_pt(fst: "pynini.FstLike") -> "pynini.FstLike":
    """
    Apply Portuguese masculine-to-feminine conversion for cardinal strings, e.g.
        "um" -> "uma", "dois" -> "duas", "duzentos" -> "duzentas".

    Args:
        fst: FST producing masculine cardinal verbalization.

    Returns:
        FST that produces feminine form when composed with the same input.
    """
    fem_ones = pynini.cdrewrite(
        pynini.cross("um", "uma"),
        "",
        pynini.union(NEMO_SPACE, pynini.accep("[EOS]"), pynini.accep('"')),
        NEMO_SIGMA,
    )
    fem_twos = pynini.cdrewrite(
        pynini.cross("dois", "duas"),
        "",
        pynini.union(NEMO_SPACE, pynini.accep("[EOS]"), pynini.accep('"')),
        NEMO_SIGMA,
    )
    fem_hundreds = pynini.cdrewrite(
        pynini.cross("entos", "entas"),
        pynini.union("duz", "trez", "quatroc", "quinh", "seisc", "setec", "oitoc", "novec"),
        pynini.union(NEMO_SPACE, pynini.accep("[EOS]"), pynini.accep('"')),
        NEMO_SIGMA,
    )
    return fst @ fem_ones @ fem_twos @ fem_hundreds
