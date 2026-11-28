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

from nemo_text_processing.text_normalization.en.graph_utils import (
    NEMO_DIGIT,
    NEMO_SIGMA,
    NEMO_SPACE,
    GraphFst,
    delete_space,
)
from nemo_text_processing.text_normalization.tr.graph_utils import TR_ALPHA, attach_suffix
from nemo_text_processing.text_normalization.tr.utils import get_abs_path

# Turkish groups thousands with a dot: "1.250.000"
THOUSANDS_SEPARATOR = "."
MAX_DIGITS = 18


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


class CardinalFst(GraphFst):
    """
    Finite state transducer for classifying cardinals, e.g.
        "1000" -> cardinal { integer: "bin" }
        "1.250.000" -> cardinal { integer: "bir milyon iki yüz elli bin" }
        "-5" -> cardinal { negative: "true" integer: "beş" }
        "4'e" -> cardinal { integer: "dörde" }
        "0532" -> cardinal { integer: "sıfır beş üç iki" }

    Turkish says "yüz" and "bin" for 100 and 1000 (not "bir yüz", "bir bin"), but "bir milyon" and up.
    A number written with a leading zero is an identifier and is read digit by digit.

    Args:
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, deterministic: bool = True):
        super().__init__(name="cardinal", kind="classify", deterministic=deterministic)

        zero = pynini.string_file(get_abs_path("data/number/zero.tsv"))
        digit = pynini.string_file(get_abs_path("data/number/digit.tsv"))
        tens = pynini.string_file(get_abs_path("data/number/tens.tsv"))
        insert_space = pynutil.insert(NEMO_SPACE)

        # "00".."99" with at least one non-zero digit: "05" -> "beş", "40" -> "kırk", "45" -> "kırk beş"
        two_digits = pynini.union(
            pynutil.delete("0") + digit,
            tens + pynutil.delete("0"),
            tens + insert_space + digit,
        )
        self.two_digits = two_digits.optimize()

        hundred = pynini.union(
            pynini.cross("1", "yüz"),
            ((NEMO_DIGIT - "0" - "1") @ digit) + pynutil.insert(" yüz"),
        )
        # "000".."999" with at least one non-zero digit
        three_digits = pynini.union(
            hundred + pynutil.delete("00"),
            hundred + insert_space + two_digits,
            pynutil.delete("0") + two_digits,
        )
        self.three_digits = three_digits.optimize()

        def scale(word: str) -> "pynini.FstLike":
            return pynini.union(pynutil.delete("000"), three_digits + pynutil.insert(f" {word} "))

        thousands = pynini.union(
            pynutil.delete("000"),
            pynini.cross("001", "bin "),
            ((NEMO_DIGIT**3 - "000" - "001") @ three_digits) + pynutil.insert(" bin "),
        )
        units = pynini.union(pynutil.delete("000"), three_digits)

        graph = scale("katrilyon") + scale("trilyon") + scale("milyar") + scale("milyon") + thousands + units

        clean_output = (
            pynini.cdrewrite(delete_space, "[BOS]", "", NEMO_SIGMA)
            @ pynini.cdrewrite(delete_space, "", "[EOS]", NEMO_SIGMA)
            @ pynini.cdrewrite(
                pynini.cross(pynini.closure(NEMO_SPACE, 2), NEMO_SPACE),
                TR_ALPHA,
                TR_ALPHA,
                NEMO_SIGMA,
            )
        ).optimize()

        positive = (
            ((NEMO_DIGIT - "0") + pynini.closure(NEMO_DIGIT, 0, MAX_DIGITS - 1))
            @ pynini.cdrewrite(pynini.closure(pynutil.insert("0")), "[BOS]", "", NEMO_SIGMA)
            @ NEMO_DIGIT**MAX_DIGITS
            @ graph
            @ clean_output
        )

        # The spoken form of a plain number, with optional thousand dots: used inside decimals, money, dates...
        self.graph = (filter_thousands(positive) | zero).optimize()

        # Digit by digit, for identifiers and the digits after a decimal comma: "0532" -> "sıfır beş üç iki"
        single_digit = zero | digit
        self.digits = (single_digit + pynini.closure(insert_space + single_digit)).optimize()
        leading_zero = ("0" + pynini.closure(NEMO_DIGIT, 1)) @ self.digits

        number = self.graph | pynutil.add_weight(leading_zero, 0.01)
        number |= attach_suffix(number)

        optional_minus = pynini.closure(pynutil.insert("negative: ") + pynini.cross("-", '"true" '), 0, 1)
        final_graph = optional_minus + pynutil.insert('integer: "') + number + pynutil.insert('"')
        self.fst = self.add_tokens(final_graph).optimize()
