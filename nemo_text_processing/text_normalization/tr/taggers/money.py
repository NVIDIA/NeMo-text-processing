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

from nemo_text_processing.text_normalization.en.graph_utils import NEMO_DIGIT, NEMO_SPACE, GraphFst
from nemo_text_processing.text_normalization.tr.graph_utils import APOSTROPHE
from nemo_text_processing.text_normalization.tr.utils import get_abs_path, load_labels

# Symbols that may also stand before the amount: "$100", "₺1.250,50"
PREFIX_SYMBOLS = {"$", "€", "£", "₺"}
LIRA_CODES = {"TL", "₺", "TRY"}


class MoneyFst(GraphFst):
    """
    Finite state transducer for classifying money, e.g.
        "1.250,50 TL" -> money { integer_part: "bin iki yüz elli" currency_maj: "lira" fractional_part: "elli"
            currency_min: "kuruş" preserve_order: true }
        "2450.75 TL" -> money { integer_part: "iki bin dört yüz elli" currency_maj: "lira" fractional_part: "yetmiş beş"
            currency_min: "kuruş" preserve_order: true }
        "$100" -> money { integer_part: "yüz" currency_maj: "dolar" preserve_order: true }
        "0,50 TL" -> money { fractional_part: "elli" currency_min: "kuruş" preserve_order: true }
        "100 TL'ye" -> money { integer_part: "yüz" currency_maj: "liraya" preserve_order: true }

    The minor unit is read as a number of hundredths: "1,5 TL" is "bir lira elli kuruş". A dot followed by one or two
    digits is a decimal point ("2450.75 TL"); followed by three it groups thousands ("1.250 TL").

    A suffix written after "TL" follows how the letters are read ("TL'ye"), so it is re-harmonised for "lira"
    ("liraya").

    Args:
        cardinal: CardinalFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, cardinal: GraphFst, deterministic: bool = True):
        super().__init__(name="money", kind="classify", deterministic=deterministic)

        lira_suffix = pynini.string_file(get_abs_path("data/money/lira_suffix.tsv"))
        integer = pynutil.insert('integer_part: "') + cardinal.graph + pynutil.insert('"')
        # with a minor part, "0,50 TL" is only "elli kuruş": no zero major path, so there is no tie for Sparrowhawk
        # to break differently from pynini
        nonzero_integer = (
            pynutil.insert('integer_part: "')
            + ((pynini.closure(NEMO_DIGIT | ".", 1) - "0") @ cardinal.graph)
            + pynutil.insert('"')
        )

        # minor unit as hundredths: "5" -> "elli", "05" -> "beş", "50" -> "elli"; "0" / "00" is not read
        minor_digits = (
            pynini.union((NEMO_DIGIT - "0") + pynutil.insert("0"), NEMO_DIGIT**2 - "00") @ cardinal.two_digits
        ).optimize()
        no_minor = pynutil.delete(pynini.union(",", ".") + pynini.union("0", "00"))
        separator = pynutil.delete(pynini.union(",", "."))
        optional_space = pynini.closure(pynutil.delete(NEMO_SPACE), 0, 1)

        graphs = []
        for code, major, minor in load_labels(get_abs_path("data/money/currency.tsv")):
            maj = pynutil.insert(f' currency_maj: "{major}"')
            fractional = pynutil.insert(' fractional_part: "') + separator + minor_digits + pynutil.insert('"')
            mino = pynutil.insert(f' currency_min: "{minor}"')
            amount = pynini.union(
                integer + pynini.closure(no_minor, 0, 1) + maj,
                nonzero_integer + maj + fractional + mino,
                pynutil.delete("0") + fractional + mino,
            )
            amount += pynutil.insert(" preserve_order: true")
            delete_code = pynutil.delete(code)
            graphs.append(amount + optional_space + delete_code)
            if code in PREFIX_SYMBOLS:
                graphs.append(delete_code + optional_space + amount)
            if code in LIRA_CODES:
                inflected = (
                    integer
                    + pynini.closure(no_minor, 0, 1)
                    + pynutil.insert(f' currency_maj: "{major}')
                    + optional_space
                    + delete_code
                    + pynutil.delete(APOSTROPHE)
                    + lira_suffix
                    + pynutil.insert('" preserve_order: true')
                )
                graphs.append(inflected)

        self.graph = pynini.union(*graphs).optimize()
        self.fst = self.add_tokens(self.graph).optimize()
