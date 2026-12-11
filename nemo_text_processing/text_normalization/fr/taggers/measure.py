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
    NEMO_NON_BREAKING_SPACE,
    NEMO_SIGMA,
    GraphFst,
    convert_space,
    delete_zero_or_one_space,
    insert_space,
)
from nemo_text_processing.text_normalization.fr.utils import get_abs_path


class MeasureFst(GraphFst):
    """
    Finite state transducer for classifying measure, e.g.
        "18%" -> measure { cardinal { integer: "dix-huit" } units: "pour cent" preserve_order: true }
        "1 h" -> measure { cardinal { integer: "une" } units: "heure" preserve_order: true }
        "200 m" -> measure { cardinal { integer: "deux cents" } units: "mètres" preserve_order: true }
        "2,5 kg" -> measure { decimal { integer_part: "deux" fractional_part: "cinq" preserve_order: true } units: "kilos" preserve_order: true }
        "1/2 l" -> measure { fraction { numerator: "un" denominator: "deux" morphosyntactic_features: "ième" } units: "litre" preserve_order: true }

    Args:
        cardinal: CardinalFst
        decimal: DecimalFst
        fraction: FractionFst
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
    """

    def __init__(self, cardinal: GraphFst, decimal: GraphFst, fraction: GraphFst, deterministic: bool = True):
        super().__init__(name="measure", kind="classify", deterministic=deterministic)

        unit_singular = pynini.string_file(get_abs_path("data/measures/measurements_singular.tsv"))
        unit_plural = pynini.string_file(get_abs_path("data/measures/measurements.tsv"))
        unit_fem_symbols = pynini.string_file(get_abs_path("data/measures/measurements_fem.tsv"))

        all_unit_symbols = pynini.project(unit_singular, "input")
        unit_masc_symbols = pynini.difference(all_unit_symbols, unit_fem_symbols).optimize()

        graph_unit_singular_masc = convert_space(unit_masc_symbols @ unit_singular).optimize()
        graph_unit_plural_masc = convert_space(unit_masc_symbols @ unit_plural).optimize()
        graph_unit_singular_fem = convert_space(unit_fem_symbols @ unit_singular).optimize()
        graph_unit_plural_fem = convert_space(unit_fem_symbols @ unit_plural).optimize()

        non_denominator_units = pynini.union("%", "‰", "''", "°", "°C", "°F", "°K", "km/h", "m/h", "m/s")
        denominator_base = convert_space(pynini.difference(all_unit_symbols, non_denominator_units) @ unit_singular)
        graph_unit_denominator = (
            pynini.cross("/", "par") + pynutil.insert(NEMO_NON_BREAKING_SPACE) + denominator_base
        ).optimize()
        optional_unit_denominator = pynini.closure(
            pynutil.insert(NEMO_NON_BREAKING_SPACE) + graph_unit_denominator, 0, 1
        )

        # Give explicit compound entries (such as km/h) lower weight than generic unit + /unit composition.
        def _wrap_units(unit_graph, allow_standalone_denominator: bool = False):
            composed = pynutil.add_weight(unit_graph, -0.001) | (unit_graph + optional_unit_denominator)
            if allow_standalone_denominator:
                composed |= graph_unit_denominator
            return (pynutil.insert('units: "') + composed + pynutil.insert('"')).optimize()

        units_singular_masc = _wrap_units(graph_unit_singular_masc, allow_standalone_denominator=True)
        units_plural_masc = _wrap_units(graph_unit_plural_masc, allow_standalone_denominator=True)
        units_singular_fem = _wrap_units(graph_unit_singular_fem)
        units_plural_fem = _wrap_units(graph_unit_plural_fem)

        optional_minus = pynini.closure(pynini.accep("-"), 0, 1)
        optional_minus_tag = pynini.closure(pynutil.insert("negative: ") + pynini.cross("-", '"true" '), 0, 1)

        cardinal_masc = (
            pynutil.insert("cardinal { ")
            + optional_minus_tag
            + pynutil.insert('integer: "')
            + cardinal.all_nums_masc
            + pynutil.insert('" }')
        ).optimize()
        cardinal_fem = (
            pynutil.insert("cardinal { ")
            + optional_minus_tag
            + pynutil.insert('integer: "')
            + cardinal.all_nums_fem
            + pynutil.insert('" }')
        ).optimize()

        cardinal_digits = pynini.closure(NEMO_DIGIT | pynini.accep(" "), 1)
        singular_input = (optional_minus + pynini.union("0", "1")).optimize()
        plural_input = (optional_minus + pynini.difference(cardinal_digits, pynini.union("0", "1"))).optimize()

        unit_separator = insert_space + delete_zero_or_one_space

        subgraph_cardinal = (
            ((singular_input @ cardinal_masc) + unit_separator + units_singular_masc)
            | ((plural_input @ cardinal_masc) + unit_separator + units_plural_masc)
            | ((singular_input @ cardinal_fem) + unit_separator + units_singular_fem)
            | ((plural_input @ cardinal_fem) + unit_separator + units_plural_fem)
        )

        # Decimals take masculine numeral readings before "virgule" and singular units for values < 2.
        decimal_masc = (decimal.fst @ pynini.cdrewrite(pynini.cross('une"', 'un"'), "", "", NEMO_SIGMA)).optimize()
        decimal_singular_input = (
            optional_minus + pynini.union("0", "1") + pynini.accep(",") + pynini.closure(NEMO_DIGIT, 1)
        ).optimize()
        decimal_plural_input = pynini.difference(
            pynini.project(decimal_masc, "input"), decimal_singular_input
        ).optimize()

        units_singular_all = (units_singular_masc | units_singular_fem).optimize()
        units_plural_all = (units_plural_masc | units_plural_fem).optimize()

        subgraph_decimal = ((decimal_singular_input @ decimal_masc) + unit_separator + units_singular_all) | (
            (decimal_plural_input @ decimal_masc) + unit_separator + units_plural_all
        )

        fraction_masc = (fraction.fst @ pynini.cdrewrite(pynini.cross('une"', 'un"'), "", "", NEMO_SIGMA)).optimize()
        fraction_singular_input = (optional_minus + pynini.accep("1/") + pynini.closure(NEMO_DIGIT, 1)).optimize()
        fraction_plural_input = pynini.difference(
            pynini.project(fraction_masc, "input"), fraction_singular_input
        ).optimize()

        subgraph_fraction = ((fraction_singular_input @ fraction_masc) + unit_separator + units_singular_all) | (
            (fraction_plural_input @ fraction_masc) + unit_separator + units_plural_all
        )

        final_graph = subgraph_decimal | subgraph_cardinal | subgraph_fraction
        final_graph += pynutil.insert(" preserve_order: true")
        self.fst = self.add_tokens(final_graph).optimize()
