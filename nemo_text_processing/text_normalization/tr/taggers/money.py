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

from nemo_text_processing.text_normalization.en.graph_utils import NEMO_DIGIT, NEMO_SPACE, GraphFst
from nemo_text_processing.text_normalization.en.utils import load_labels
from nemo_text_processing.text_normalization.tr.graph_utils import attach_suffix
from nemo_text_processing.text_normalization.tr.utils import get_abs_path

# Symbols that may also stand before the amount: "$100", "₺1.250,50"
PREFIX_SYMBOLS = {"$", "€", "£", "₺"}


class MoneyFst(GraphFst):
    """
    Finite state transducer for classifying money, e.g.
        "1.250,50 TL" -> money { integer_part: "bin iki yüz elli" currency_maj: "lira" fractional_part: "elli"
            currency_min: "kuruş" preserve_order: true }
        "2450.75 TL" -> money { integer_part: "iki bin dört yüz elli" currency_maj: "lira" fractional_part: "yetmiş beş"
            currency_min: "kuruş" preserve_order: true }
        "0,50 TL" -> money { fractional_part: "elli" currency_min: "kuruş" preserve_order: true }
        "1.250,50 TL'ye" -> money { ... fractional_part: "elli" currency_min: "kuruşa" preserve_order: true }
        "100 TL'dir" -> money { integer_part: "yüz" currency_maj: "liradır" preserve_order: true }
        "$1,250.00" -> money { integer_part: "bin iki yüz elli" currency_maj: "dolar" preserve_order: true }

    The minor unit is read as hundredths: "1,5 TL" is "bir lira elli kuruş". A dot followed by one or two digits is a
    decimal point ("2450.75 TL"); followed by three it groups thousands ("1.250 TL"). A comma followed by three digits
    groups thousands the English way ("10,000 TL"), since an amount has at most two minor digits.

    A suffix after the currency goes on the last word read (the minor unit if there is one) and is rebuilt for it,
    since the writer chose it for the letters ("TL'ye" -> "liraya").

    Args:
        cardinal: CardinalFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, cardinal: GraphFst, deterministic: bool = True):
        super().__init__(name="money", kind="classify", deterministic=deterministic)

        def field(name, graph, first=False):
            return pynutil.insert(("" if first else " ") + f"{name}: \"") + graph + pynutil.insert("\"")

        def with_optional_suffix(graph):
            return graph | attach_suffix(graph)

        up_to_three = pynini.closure(NEMO_DIGIT, 1, 3) - pynini.union("0", "00", "000")
        english_thousands = up_to_three + pynini.closure(pynutil.delete(",") + NEMO_DIGIT**3, 1)
        nonzero = pynini.closure(NEMO_DIGIT | pynini.union(".", ","), 1) - "0"  # written amounts other than "0"

        # minor unit as hundredths: "5" -> "elli", "05" -> "beş", "50" -> "elli"; "0" / "00" is not read
        minor_digits = (
            pynini.union((NEMO_DIGIT - "0") + pynutil.insert("0"), NEMO_DIGIT**2 - "00") @ cardinal.two_digits
        ).optimize()
        zero_minor = pynini.union("0", "00")

        # (integer reading, separator before the minor unit)
        amounts = [
            (cardinal.graph, pynini.union(",", ".")),
            (english_thousands @ cardinal.graph, pynini.accep(".")),
        ]
        optional_space = pynini.closure(pynutil.delete(NEMO_SPACE), 0, 1)

        graphs = []
        currencies = load_labels(get_abs_path("data/money/currency.tsv"))
        # lower-case codes after an amount ("100 tl"), but not "try", which is an English word
        currencies += [
            [code.lower(), major, minor] for code, major, minor in currencies if code.isupper() and code != "TRY"
        ]
        for code, major, minor in currencies:
            delete_code = pynutil.delete(code)
            for integer, sep in amounts:
                integer_part = field("integer_part", integer, first=True)
                nonzero_part = field("integer_part", nonzero @ integer, first=True)
                fractional = field("fractional_part", pynutil.delete(sep) + minor_digits)
                fractional_first = field("fractional_part", pynutil.delete(sep) + minor_digits, first=True)
                no_minor = pynini.closure(pynutil.delete(sep + zero_minor), 0, 1)

                after = optional_space + delete_code  # "100 TL"
                major_only = (
                    integer_part
                    + no_minor
                    + field("currency_maj", with_optional_suffix(after + pynutil.insert(major)))
                )
                with_minor = (
                    nonzero_part
                    + field("currency_maj", pynutil.insert(major))
                    + fractional
                    + field("currency_min", with_optional_suffix(after + pynutil.insert(minor)))
                )
                minor_only = (
                    pynutil.delete("0")
                    + fractional_first
                    + field("currency_min", with_optional_suffix(after + pynutil.insert(minor)))
                )
                graphs += [major_only, with_minor, minor_only]

                if code in PREFIX_SYMBOLS:  # "$100", "₺1.250,50"; a suffix follows the digits: "$100'e"
                    before = delete_code + optional_space
                    graphs += [
                        before
                        + integer_part
                        + no_minor
                        + field("currency_maj", with_optional_suffix(pynutil.insert(major))),
                        before
                        + nonzero_part
                        + field("currency_maj", pynutil.insert(major))
                        + fractional
                        + field("currency_min", with_optional_suffix(pynutil.insert(minor))),
                    ]

        self.graph = (pynini.union(*graphs) + pynutil.insert(" preserve_order: true")).optimize()
        self.fst = self.add_tokens(self.graph).optimize()
