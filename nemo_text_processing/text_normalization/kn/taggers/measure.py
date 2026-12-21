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

from nemo_text_processing.text_normalization.kn.graph_utils import (
    MINUS,
    NEMO_NOT_QUOTE,
    NEMO_SIGMA,
    NEMO_SPACE,
    GraphFst,
    delete_space,
    insert_space,
)
from nemo_text_processing.text_normalization.kn.utils import get_abs_path


class MeasureFst(GraphFst):
    """
    Finite state transducer for classifying measure, e.g.
        5 Mm -> measure { cardinal { integer: "ಐದು" } units: "ಮೆಗಾಮೀಟರ್" }
        -2.5 hr -> measure { cardinal { negative: "true" integer: "ಎರಡೂವರೆ" } units: "ಗಂಟೆ" }

    Args:
        cardinal: CardinalFst
        decimal: DecimalFst
        fraction: FractionFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, cardinal: GraphFst, decimal: GraphFst, fraction: GraphFst, deterministic: bool = True):
        super().__init__(name="measure", kind="classify", deterministic=deterministic)

        quarterly_map = pynini.string_file(get_abs_path("data/measure/quarterly_units_map.tsv"))
        quarterly_list = pynini.string_file(get_abs_path("data/measure/quarterly_units_list.tsv"))
        all_units = pynini.union(
            pynini.string_file(get_abs_path("data/measure/unit.tsv")), quarterly_map
        ).optimize()
        quarterly_units = pynini.union(quarterly_map, quarterly_list).optimize()
        multiplication = pynini.string_file(get_abs_path("data/measure/multiplication_symbol.tsv"))
        decimal_to_fraction = pynini.string_file(get_abs_path("data/measure/decimal_to_fraction.tsv"))
        lengthen_suffix = pynini.string_file(get_abs_path("data/fraction/lengthen_suffixes.tsv"))
        words = pynini.string_file(get_abs_path("data/fraction/words.tsv"))
        zero = pynini.project(pynini.string_file(get_abs_path("data/numbers/zero.tsv")), "input")

        number = cardinal.final_graph
        negative = pynini.closure(pynutil.insert("negative: ") + pynini.cross(MINUS, '"true" '), 0, 1)
        cardinal_open = pynutil.insert("cardinal { ")
        integer_open = pynutil.insert('integer: "')
        integer_close = pynutil.insert('" }')
        units_open = delete_space + pynutil.insert(' units: "')
        quote = pynutil.insert('"')

        cardinal_signed = (cardinal_open + negative + integer_open + number + integer_close).optimize()

        percent_symbol = pynini.accep("%")
        percent_word = pynini.project(percent_symbol @ all_units, "output")
        unit_inputs = pynini.difference(pynini.project(all_units, "input").optimize(), percent_symbol)
        units = units_open + (unit_inputs @ all_units).optimize() + quote

        fraction_words = fraction.fst @ (
            pynutil.delete('fraction { morphosyntactic_features: "')
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + pynutil.delete('" }')
        )
        fraction_word = (decimal_to_fraction @ fraction_words).optimize()

        ends_in_suffix = NEMO_SIGMA + pynini.project(lengthen_suffix, "input")
        integer_digits = pynini.project(number @ ends_in_suffix, "input").optimize()
        as_fraction = integer_digits + insert_space + decimal_to_fraction | (
            pynini.closure(pynutil.delete(zero), 0, 1) + decimal_to_fraction
        )
        lengthen_before_word = pynini.cdrewrite(
            lengthen_suffix,
            "",
            pynini.accep(NEMO_SPACE) + pynini.project(fraction_word, "output").optimize() + pynini.accep("[EOS]"),
            NEMO_SIGMA,
        )
        lengthened = as_fraction @ fraction_words @ lengthen_before_word

        round_integers = pynini.difference(
            pynini.project(number, "input"), pynini.union(integer_digits, zero)
        ).optimize()
        conjunction = pynini.project(pynini.accep("CONNECTOR") @ words, "output")
        with_conjunction = (
            (round_integers @ number) + insert_space + pynutil.insert(conjunction) + insert_space + fraction_word
        )
        half_quarter = pynini.union(lengthened, with_conjunction).optimize()

        graph_half_quarter = (
            cardinal_open
            + negative
            + integer_open
            + half_quarter
            + integer_close
            + units_open
            + quarterly_units
            + quote
        )
        graph_cardinal = cardinal_open + negative + integer_open + (number | fraction_words) + integer_close + units

        graph_decimal = decimal.fst + units
        decimal_inputs = pynini.difference(
            pynini.project(graph_decimal, "input").optimize(),
            pynini.project(graph_half_quarter, "input").optimize(),
        )
        graph_decimal = (decimal_inputs @ graph_decimal).optimize()

        graph_percent = (
            pynutil.insert('units: "')
            + pynutil.insert(percent_word)
            + pynutil.insert('" ')
            + (cardinal_signed | decimal.fst)
            + pynutil.insert(" preserve_order: true")
            + delete_space
            + pynutil.delete(percent_symbol)
        )

        operand = (cardinal_signed | decimal.fst).optimize()
        times = units_open + multiplication + quote
        next_token = pynutil.insert(" } } tokens { ")
        last_operand = (
            operand @ (NEMO_SIGMA + pynutil.delete(" }"))
            | pynutil.insert("measure { ") + operand + units
        )
        graph_dimension = (
            operand
            + times
            + pynini.closure(next_token + pynutil.insert("measure { ") + delete_space + operand + times)
            + next_token
            + delete_space
            + last_operand
        )

        graph = graph_half_quarter | graph_cardinal | graph_decimal | graph_percent | graph_dimension
        self.graph = graph.optimize()
        self.fst = self.add_tokens(self.graph)