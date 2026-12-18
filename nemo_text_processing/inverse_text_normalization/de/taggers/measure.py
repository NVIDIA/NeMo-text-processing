# Copyright (c) 2021, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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
from pynini.examples import plurals
from pynini.lib import pynutil

from nemo_text_processing.inverse_text_normalization.de.graph_utils import (
    DE_LOWER,
    NEMO_DIGIT,
    NEMO_LOWER,
    NEMO_SIGMA,
    NEMO_SPACE,
    TO_UPPER,
    GraphFst,
)
from nemo_text_processing.inverse_text_normalization.de.utils import get_abs_path, load_labels


class MeasureFst(GraphFst):
    """
    Finite state transducer for classifying measure. Allows for plural forms of SI units.
        e.g. zwei kilogramm -> measure { cardinal { integer: "2" } units: "kg" }
        e.g. minus siebenundsechzig kilogramm -> measure { cardinal { negative: "-" integer: "67" } units: "kg" }
        e.g. eins komma fünf kilometer pro stunde -> measure { decimal { integer_part: "1" fractional_part: "5" } units: "km/h" }
        e.g. drei viertel ohm -> measure { fraction { numerator: "3" denominator: "4" } units: "ω" }
        e.g. ein meter fünfzig -> measure { decimal { integer_part: "1" fractional_part: "50" } units: "m" }

    Args:
        cardinal: CardinalFst
        decimal: DecimalFst
        fraction: FractionFst
    """

    def __init__(
        self,
        cardinal: GraphFst,
        decimal: GraphFst,
        fraction: GraphFst,
    ):
        super().__init__(name="measure", kind="classify")
        graph_SI_abbr = pynini.string_file(get_abs_path("data/measure/measurements.tsv"))
        plural_to_singular_exceptions = pynini.string_file(get_abs_path("data/measure/plural_to_singular.tsv"))
        plural_suffixes = load_labels(get_abs_path("data/measure/plural_suffixes.tsv"))
        denominator_markers = pynini.string_file(get_abs_path("data/measure/denominator_markers.tsv"))
        scrambled_units = [unit for unit, in load_labels(get_abs_path("data/measure/scrambled_units.tsv"))]

        cardinals = pynutil.insert('integer: "') + cardinal.graph_no_exception + pynutil.insert('"')
        cardinals_no_separators = cardinal.graph_no_exception @ pynini.cdrewrite(
            pynutil.delete("."), "", "", NEMO_SIGMA
        )
        decimals = decimal.final_graph_wo_negative
        fractions = fraction.graph_wo_negative

        graph_suffixes = pynini.union(
            *[
                NEMO_SIGMA + pynini.accep(lemma_ending) + pynutil.delete(plural_ending)
                for lemma_ending, plural_ending in plural_suffixes
            ]
        )
        depluralized = plurals._priority_union(plural_to_singular_exceptions, graph_suffixes, NEMO_SIGMA).optimize()
        graph_SI = (depluralized @ graph_SI_abbr) | graph_SI_abbr

        graph_denominator = denominator_markers + pynutil.delete(NEMO_SPACE) + graph_SI
        graph_unit = (
            pynutil.insert('units: "')
            + (
                graph_SI
                | graph_denominator
                | pynutil.add_weight(graph_SI + pynutil.delete(NEMO_SPACE) + graph_denominator, 0.01)
            )
            + pynutil.insert('"')
        )

        # Only units with a decimal subdivision take a scrambled tail: "ein Meter fünfzig" is 1,50 m.
        graph_SI_scrambled = (graph_SI @ pynini.union(*scrambled_units)).optimize()
        graph_unit_scrambled = pynutil.insert('units: "') + graph_SI_scrambled + pynutil.insert('"')

        graph_cardinal = (
            pynutil.insert("cardinal {")
            + pynutil.insert(NEMO_SPACE)
            + cardinal.optional_minus_graph
            + cardinals
            + pynutil.insert(NEMO_SPACE)
            + pynutil.insert("}")
        )

        graph_decimal = (
            pynutil.insert("decimal {")
            + pynutil.insert(NEMO_SPACE)
            + cardinal.optional_minus_graph
            + decimals
            + pynutil.insert(NEMO_SPACE)
            + pynutil.insert("}")
        )

        scrambled_tail = cardinals_no_separators | pynutil.add_weight(decimal.graph_string_of_digits, 0.01)
        scrambled_in_reading_order = (
            cardinal.optional_minus_graph
            + pynutil.insert('integer_part: "')
            + cardinal.graph_no_exception
            + pynutil.insert('"')
            + pynini.accep(NEMO_SPACE)
            + graph_unit_scrambled
            + pynini.accep(NEMO_SPACE)
            + pynutil.insert('fractional_part: "')
            + scrambled_tail
            + pynutil.insert('"')
        )

        # The unit is read between the numbers, so a single pass has to emit it there and reorder afterwards.
        integer_chars = pynini.closure(NEMO_DIGIT | pynini.accep("."), 1)
        digits = pynini.closure(NEMO_DIGIT, 1)
        negative_field = pynini.accep('negative: "-" ')
        reorder_unit_last = pynini.union(
            *[
                pynutil.insert("decimal { ")
                + negative_field.ques
                + pynini.accep('integer_part: "')
                + integer_chars
                + pynini.accep('"')
                + pynutil.delete(f' units: "{unit}"')
                + pynini.accep(NEMO_SPACE)
                + pynini.accep('fractional_part: "')
                + digits
                + pynini.accep('"')
                + pynutil.insert(" }")
                + pynutil.insert(f' units: "{unit}"')
                for unit in scrambled_units
            ]
        ).optimize()
        graph_decimal_scrambled = (scrambled_in_reading_order @ reorder_unit_last).optimize()

        graph_fraction = (
            pynutil.insert("fraction {")
            + pynutil.insert(NEMO_SPACE)
            + cardinal.optional_minus_graph
            + fractions
            + pynutil.insert(NEMO_SPACE)
            + pynutil.insert("}")
        )

        address = self.get_address_graph(cardinal)
        address = (
            pynutil.insert('units: "address" cardinal { integer: "')
            + address
            + pynutil.insert('" } preserve_order: true')
        )

        graphs_combined = graph_cardinal | pynutil.add_weight(graph_decimal, 0.01) | graph_fraction
        final_graph = (
            (graphs_combined + pynini.accep(NEMO_SPACE) + graph_unit)
            | graph_decimal_scrambled
            | pynutil.add_weight(address, 1.0)
        )

        final_graph = self.add_tokens(final_graph)
        self.fst = final_graph.optimize()

    def get_address_graph(self, cardinal: GraphFst):
        """
        Finite state transducer for classifying German addresses: street, house number and optionally
        postal code and city. The postal code can be read digit by digit or in two-digit groups.
            e.g. hauptstraße zwölf a -> units: "address" cardinal { integer: "Hauptstraße 12a" } preserve_order: true
            e.g. berliner allee fünf eins null eins eins fünf berlin ->
                units: "address" cardinal { integer: "Berliner Allee 5, 10115 Berlin" } preserve_order: true

        Args:
            cardinal: CardinalFst
        """
        address_words = pynini.string_file(get_abs_path("data/address/address_word.tsv"))
        city_prefixes = pynini.string_file(get_abs_path("data/address/city_prefixes.tsv"))
        city_connectors = pynini.string_file(get_abs_path("data/address/city_connectors.tsv"))
        hyphenated_cities = pynini.string_file(get_abs_path("data/address/city.tsv"))
        indefinite_article = pynini.string_file(get_abs_path("data/numbers/indefinite_article.tsv"))

        word = TO_UPPER + pynini.closure(DE_LOWER)

        compound_street = TO_UPPER + pynini.closure(DE_LOWER, 1) + address_words
        adjective_street = TO_UPPER + pynini.closure(DE_LOWER, 1) + pynini.accep("er")
        adjective_street += pynini.accep(NEMO_SPACE) + (address_words @ word)
        # Durchkopplung: "konrad adenauer straße" -> "Konrad-Adenauer-Straße"
        street_names = pynini.string_file(get_abs_path("data/address/street_names.tsv"))
        street_name = word @ street_names
        hyphen_street = (
            street_name
            + pynini.closure(pynini.cross(NEMO_SPACE, "-") + street_name, 1, 2)
            + pynini.cross(NEMO_SPACE, "-")
            + (address_words @ word)
        )
        street = compound_street | adjective_street | hyphen_street

        house_number = cardinal.graph_no_exception @ (pynini.difference(NEMO_DIGIT, "0") + NEMO_DIGIT ** (0, 2))
        house_number += pynini.closure(pynutil.delete(NEMO_SPACE) + NEMO_LOWER, 0, 1)

        digit = pynini.string_file(get_abs_path("data/numbers/digits.tsv")) | pynini.string_file(
            get_abs_path("data/numbers/zero.tsv")
        )
        digit = pynini.difference(NEMO_SIGMA, indefinite_article) @ digit
        two_digits = cardinal.graph_no_exception @ (NEMO_DIGIT**2)
        postal_code = (digit | two_digits) + pynini.closure(pynutil.delete(NEMO_SPACE) + (digit | two_digits))
        postal_code = postal_code @ (NEMO_DIGIT**5)

        # "frankfurt am main" -> "Frankfurt am Main", "bad homburg" -> "Bad Homburg"
        city_tail = pynini.closure(pynini.accep(NEMO_SPACE) + city_connectors, 1) + pynini.accep(NEMO_SPACE) + word
        city_name = (
            pynini.closure((city_prefixes @ word) + pynini.accep(NEMO_SPACE), 0, 1)
            + word
            + pynini.closure(city_tail, 0, 1)
        )
        city_name |= pynutil.add_weight(hyphenated_cities, -0.01)
        city = pynutil.delete(NEMO_SPACE) + pynutil.insert(", ") + postal_code + pynini.accep(NEMO_SPACE) + city_name

        address = street + pynini.accep(NEMO_SPACE) + house_number + pynini.closure(city, 0, 1)
        return address.optimize()
