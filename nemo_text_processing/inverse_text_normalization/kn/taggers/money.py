# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

from nemo_text_processing.inverse_text_normalization.kn.graph_utils import (
    NEMO_KN_DIGIT,
    GraphFst,
    delete_required_space,
    insert_field,
    insert_space,
)
from nemo_text_processing.inverse_text_normalization.kn.utils import get_abs_path, load_labels


class MoneyFst(GraphFst):
    """
    Finite state transducer for classifying Kannada money, e.g.
        ಹತ್ತು ರೂಪಾಯಿ ಐವತ್ತು ಪೈಸೆ -> money { integer_part: "೧೦" fractional_part: "೫೦" currency_maj: "₹" }
        ಒಂದು ಬಿಂದು ಐದು ಕೋಟಿ ರೂಪಾಯಿ
            -> money { integer_part: "೧" fractional_part: "೫" quantity: "ಕೋಟಿ" currency_maj: "₹" }

    Args:
        cardinal: CardinalFst
        decimal: DecimalFst
    """

    def __init__(self, cardinal: GraphFst, decimal: GraphFst):
        super().__init__(name="money", kind="classify")

        def by_symbol(name: str) -> dict:
            words = {}
            for symbol, word in load_labels(get_abs_path(f"data/money/{name}.tsv")):
                words.setdefault(symbol, []).append(word)
            return {symbol: pynutil.delete(pynini.union(*spoken)) for symbol, spoken in words.items()}

        major, minor = by_symbol("currency_major"), by_symbol("currency_minor")
        # ಪೈಸೆ belongs to several currencies, so an amount without a major unit needs a default.
        # ಸೆಂಟ್ has none, because it is also a unit of land: "ಮೂರು ಸೆಂಟ್ ಜಾಗ"
        minor_default = [row[0] for row in load_labels(get_abs_path("data/money/minor_default.tsv"))]

        number = cardinal.graph_no_exception
        hundredths = cardinal.graph_teens_and_ties | pynutil.insert("೦") + cardinal.graph_digit | NEMO_KN_DIGIT**2
        integer = insert_field("integer_part", number)
        space = delete_required_space + insert_space

        graphs = []
        for symbol, unit in major.items():
            currency = insert_field("currency_maj", pynutil.insert(pynini.escape(symbol)))
            amount = integer | decimal.graph | decimal.graph_quarters | decimal.graph_without_integer
            graphs.append(amount + space + unit + currency)
            if symbol in minor:
                fractional = insert_field("fractional_part", hundredths) + delete_required_space + minor[symbol]
                graphs.append(integer + delete_required_space + unit + space + fractional + insert_space + currency)
                if symbol in minor_default:
                    graphs.append(pynutil.insert('integer_part: "೦" ') + fractional + insert_space + currency)

        self.fst = self.add_tokens(pynini.union(*graphs)).optimize()
