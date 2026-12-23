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

import string

import pynini
from pynini.lib import pynutil

from nemo_text_processing.text_normalization.en.graph_utils import NEMO_CHAR, NEMO_DIGIT, NEMO_SPACE, GraphFst
from nemo_text_processing.text_normalization.en.utils import load_labels
from nemo_text_processing.text_normalization.tr.graph_utils import APOSTROPHE, SUFFIX, name_tokens
from nemo_text_processing.text_normalization.tr.utils import get_abs_path


def number_pairs():
    """
    Acceptors over "a-b" for numbers of up to three digits: (a < b, a >= b or a zero on either side).

    An fst cannot compare two numbers in general, but up to three digits the pairs can be enumerated by length and
    by the first digit where they differ. Note that fst ** 0 is an unbounded closure in pynini, hence digits().
    """
    separator = pynini.closure(NEMO_SPACE, 0, 1) + pynini.union("-", "–") + pynini.closure(NEMO_SPACE, 0, 1)

    def digits(n):
        return NEMO_DIGIT**n if n > 0 else pynini.accep("")

    def number(n):
        return (NEMO_DIGIT - "0") + digits(n - 1)

    any_number = pynini.union(*[number(n) for n in range(1, 4)])
    less, not_less = [], []
    # a zero on either side is a score: "3-0", "2-0'lık", "0-3 yenildi", "0-0"
    not_less += ["0" + separator + (any_number | "0"), any_number + separator + "0"]
    for na in range(1, 4):
        for nb in range(1, 4):
            if na != nb:
                (less if na < nb else not_less).append(number(na) + separator + number(nb))
    for n in range(1, 4):
        for k in range(n):  # length of the shared prefix
            prefixes = [""] if k == 0 else [str(p) for p in range(10 ** (k - 1), 10**k)]
            rest = digits(n - k - 1)
            for prefix in prefixes:
                for d1 in string.digits:
                    for d2 in string.digits:
                        if d1 == d2 or (k == 0 and "0" in (d1, d2)):
                            continue
                        branch = prefix + d1 + rest + separator + prefix + d2 + rest
                        (less if d1 < d2 else not_less).append(branch)
        not_less += [str(x) + separator + str(x) for x in range(10 ** (n - 1), 10**n)]
    return pynini.union(*less).optimize(), pynini.union(*not_less).optimize()


class RangeFst(GraphFst):
    """
    Finite state transducer for ranges, scores and dimensions, read with the composed taggers and verbalizers of the
    classes on both sides and emitted as a name token, e.g.
        "3-5 iş günü" -> tokens { name: "üç ile beş" } ...
        "09.00-17.30" -> "dokuz ile on yedi otuz"
        "1914-1918" -> "bin dokuz yüz on dört ile bin dokuz yüz on sekiz"
        "3000-1200" (after "MÖ") -> "üç bin ile bin iki yüz"
        "23-25 Aralık" -> "yirmi üç ile yirmi beş aralık"
        "12 Nisan - 30 Haziran 2024" -> "on iki nisan ile otuz haziran iki bin yirmi dört"
        "36,5-37,2 °C" -> "otuz altı buçuk ile otuz yedi virgül iki santigrat derece" (the unit is read once)
        "%10-20", "10-20%" -> "yüzde on ile yirmi" (the English order only for small numbers)
        "11-9", "2-0'lık" -> "on bir dokuz", "iki sıfırlık" (scores)
        "30x20x10 cm" -> "otuz çarpı yirmi çarpı on santimetre"

    Two numbers of up to three digits are compared: a < b is a range ("3-5"), a >= b or a zero is a score ("11-9",
    "2-0"). This is a heuristic: "0-24 ay" and "5-3 kişi" are read as scores.

    Args:
        units: written unit -> spoken unit (MeasureFst.units)
        composed: dict of tagger @ verbalizer fsts for "cardinal", "decimal", "date", "time", "time_in_context"
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, units: GraphFst, composed: dict, deterministic: bool = True):
        super().__init__(name="range", kind="classify", deterministic=deterministic)

        # Each concatenation copies its operands, so the sides are shared: one union of side readings is put on
        # both sides of "ile" rather than listing every pair of classes.
        number, decimal = composed["cardinal"], composed["decimal"]
        small_written = (NEMO_DIGIT - "0") + pynini.closure(NEMO_DIGIT, 0, 2) | "0"  # 0-999
        written_suffix = pynini.closure(APOSTROPHE + SUFFIX, 0, 1)
        small = pynini.compose(small_written + written_suffix, number)
        large = pynini.compose(pynini.closure(NEMO_DIGIT | ".", 4), number)  # "1914", "10.000"
        time = composed["time"] | composed["time_in_context"]
        # dates written with words only: an ISO or slashed date does not appear in a range
        date = pynini.compose(pynini.closure(pynini.difference(NEMO_CHAR, pynini.union("-", "/"))), composed["date"])
        optional_space = pynini.closure(pynutil.delete(NEMO_SPACE), 0, 1)
        to = optional_space + pynini.cross(pynini.union("-", "–"), NEMO_SPACE + "ile" + NEMO_SPACE) + optional_space
        unit = optional_space + pynutil.insert(NEMO_SPACE) + units  # read once, after the second number
        optional_unit = pynini.closure(unit, 0, 1)

        # "1914-1918", "36,5-37,2 °C", "09.00-17.30", "12 Nisan - 30 Haziran 2024", "23-25 Aralık"; two small
        # numbers are left to the comparison below
        separator = pynini.closure(NEMO_SPACE, 0, 1) + pynini.union("-", "–") + pynini.closure(NEMO_SPACE, 0, 1)
        unit_names = pynini.union(*[row[0] for row in load_labels(get_abs_path("data/measures/units.tsv"))])
        written_unit = pynini.closure(pynini.closure(NEMO_SPACE, 0, 1) + unit_names + written_suffix, 0, 1)
        two_small = (small_written + separator + small_written + written_suffix + written_unit).optimize()
        not_two_small = pynini.difference(pynini.closure(NEMO_CHAR), two_small)
        side = (time | date | decimal | large | small).optimize()
        numeric = pynini.compose(not_two_small, side + to + side)

        # two small numbers: a range ("3-5 gün") or a score ("11-9", "2-0'lık")
        less, not_less = number_pairs()
        small_pair = small + to + small
        numeric |= pynini.compose(less + written_suffix, small_pair)

        # dimensions: "30x20x10 cm"
        times = (
            optional_space + pynini.cross(pynini.union("x", "×"), NEMO_SPACE + "çarpı" + NEMO_SPACE) + optional_space
        )
        numeric |= pynini.closure(small + times, 1, 2) + small

        graph = numeric + optional_unit  # the unit is read once, after the second number
        score = optional_space + pynini.cross(pynini.union("-", "–"), NEMO_SPACE) + optional_space
        graph |= pynini.compose(not_less + written_suffix, small + score + small)

        # percent: "%10-20", "%10-%20", "10-20%"
        percent = pynutil.delete("%") + optional_space
        percent_number = small | decimal
        graph |= (
            percent
            + pynutil.insert("yüzde" + NEMO_SPACE)
            + percent_number
            + to
            + pynini.closure(percent, 0, 1)
            + percent_number
        )
        graph |= (
            pynutil.insert("yüzde" + NEMO_SPACE)
            + pynini.compose(less, small_pair)
            + optional_space
            + pynutil.delete("%")
        )

        self.graph = graph.optimize()
        self.fst = name_tokens(self.graph).optimize()
