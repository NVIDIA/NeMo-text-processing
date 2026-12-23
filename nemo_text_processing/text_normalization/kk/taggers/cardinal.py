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

from nemo_text_processing.text_normalization.en.graph_utils import NEMO_DIGIT, NEMO_SIGMA, GraphFst, insert_space
from nemo_text_processing.text_normalization.en.utils import load_labels
from nemo_text_processing.text_normalization.kk.utils import get_abs_path

HUNDRED = "жүз"

ENDING_FIELD = " morphosyntactic_features: \""

# Digits can be grouped by threes with a space, a no-break space or a narrow no-break space.
THOUSANDS_SEPARATORS = (" ", "\u00a0", "\u202f")

# Hyphen-minus and the minus sign.
MINUS_SIGNS = ("-", "\u2212")


class CardinalFst(GraphFst):
    """
    Finite state transducer for classifying cardinals, e.g.
        -23 -> cardinal { negative: "true" integer: "жиырма үш" }
        5500 -> cardinal { integer: "бес мың бес жүз" }
        1 250 000 -> cardinal { integer: "бір миллион екі жүз елу мың" }
        10-ға -> cardinal { integer: "он" morphosyntactic_features: "ға" }

    "бір" (one) is not said before "жүз" (hundred) and "мың" (thousand), e.g. 1100 -> "мың жүз",
    but it is said before "миллион" and larger scales, e.g. 1000000 -> "бір миллион".
    Thousands separators must be used consistently within a number.

    Args:
        deterministic: if True will provide a single transduction option,
            for False multiple options (used for audio-based normalization)
    """

    def __init__(self, deterministic: bool = True):
        super().__init__(name="cardinal", kind="classify", deterministic=deterministic)

        zero = pynini.string_file(get_abs_path("data/numbers/zero.tsv"))
        digit = pynini.string_file(get_abs_path("data/numbers/digit.tsv"))
        ties = pynini.string_file(get_abs_path("data/numbers/ties.tsv"))
        scales = [row[0] for row in load_labels(get_abs_path("data/numbers/quantities.tsv"))]

        # 10-99
        tens = ties + (pynutil.delete("0") | (insert_space + digit))
        # 01-99, written with two digits
        two_digits = (pynutil.delete("0") + digit) | tens
        # 1-9 hundreds, "1" -> "жүз"
        hundreds = self._drop_one(digit + pynutil.insert(f" {HUNDRED}"), "1", HUNDRED)
        # 001-999, written with three digits
        three_digits = (
            (pynutil.delete("0") + two_digits)
            | (hundreds + pynutil.delete("00"))
            | (hundreds + insert_space + two_digits)
        )
        # 1-999, written without leading zeros
        no_leading_zero = (NEMO_DIGIT - "0") + pynini.closure(NEMO_DIGIT, 0, 2)
        leading_group = no_leading_zero @ (digit | tens | three_digits)

        separators = [pynini.accep("")] + [pynutil.delete(separator) for separator in THOUSANDS_SEPARATORS]
        numbers = [zero, leading_group]
        for num_groups in range(1, len(scales) + 1):
            for separator in separators:
                numbers.append(self._grouped_number(leading_group, three_digits, scales, num_groups, separator))

        self.graph = pynini.union(*numbers).optimize()

        # A small preference for reading the sign as part of the number, so that "(-5)" is not split
        # into the punctuation "(-" and the number 5.
        minus = pynutil.add_weight(pynini.cross(pynini.union(*MINUS_SIGNS), "\"true\" "), -0.1)
        optional_minus = pynini.closure(pynutil.insert("negative: ") + minus, 0, 1)
        integer = pynutil.insert("integer: \"") + self.graph + pynutil.insert("\"")
        final_graph = optional_minus + (integer | self._with_ending(integer))
        self.fst = self.add_tokens(final_graph).optimize()

    def _with_ending(self, integer: "pynini.FstLike") -> "pynini.FstLike":
        """
        Numbers followed by a case or possessive ending after a hyphen, e.g. "10-ға" (to ten),
        "мамырдың 5-і" (the fifth of May).
        The form of an ending depends on the last number word, e.g. "10-ға" -> "онға" but "5-ке" -> "беске",
        so an ending is only accepted after the words it fits. Other endings are left as they are written,
        e.g. "24-нен", where the vowel of the possessive "24-інен" is left out.
        """
        possessive_endings = load_labels(get_abs_path("data/possessive_endings.tsv"))

        allowed = []
        all_endings = set()
        for word, sound, harmony in load_labels(get_abs_path("data/numbers/last_words.tsv")):
            # Each table has the back vowel form in the first column and the front vowel form in the second.
            column = 0 if harmony == "back" else 1
            endings = [row[column] for row in load_labels(get_abs_path(f"data/case_endings/{sound}.tsv"))]
            # The possessive takes "с" after a vowel, e.g. "20-сы" -> "жиырмасы".
            possessive = "с" if sound == "vowel" else ""
            endings += [possessive + row[column] for row in possessive_endings]
            all_endings.update(endings)
            # The last number word starts the number or follows a space.
            last_word = NEMO_SIGMA + pynini.union("\"", " ") + word + "\""
            allowed.append(last_word + ENDING_FIELD + pynini.union(*endings) + "\"")

        ending = (
            pynutil.delete("-")
            + pynutil.insert(ENDING_FIELD)
            + pynini.union(*sorted(all_endings))
            + pynutil.insert("\"")
        )
        return (integer + ending) @ pynini.union(*allowed).optimize()

    def _drop_one(self, words: "pynini.FstLike", one: str, word: str) -> "pynini.FstLike":
        """
        Reads the digit group `one` (e.g. "1" or "001") as `word` alone instead of "бір" + `word`.
        Audio-based normalization accepts both.
        """
        dropped = pynini.cross(one, word)
        if not self.deterministic:
            return words | dropped
        return ((pynini.project(words, "input") - one) @ words) | dropped

    def _grouped_number(
        self,
        leading_group: "pynini.FstLike",
        three_digits: "pynini.FstLike",
        scales: list,
        num_groups: int,
        separator: "pynini.FstLike",
    ) -> "pynini.FstLike":
        """
        Numbers with `num_groups` groups of three digits after the leading group, e.g. 12345 (1 group).
        Groups of zeros are not read, e.g. 1000005 -> "бір миллион бес".
        """

        def with_scale(group: "pynini.FstLike", one: str, scale_index: int) -> "pynini.FstLike":
            scale = scales[scale_index]
            words = group + pynutil.insert(f" {scale}")
            return self._drop_one(words, one, scale) if scale_index == 0 else words

        graph = with_scale(leading_group, "1", num_groups - 1)
        for scale_index in reversed(range(num_groups - 1)):
            graph += separator + (
                (insert_space + with_scale(three_digits, "001", scale_index)) | pynutil.delete("000")
            )
        return graph + separator + ((insert_space + three_digits) | pynutil.delete("000"))
