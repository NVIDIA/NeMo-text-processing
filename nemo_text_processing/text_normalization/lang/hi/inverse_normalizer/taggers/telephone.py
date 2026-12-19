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

from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_CHAR,
    NEMO_WHITE_SPACE,
    TokenFst,
    delete_space,
    get_abs_path,
)
from nemo_text_processing.text_normalization.base import Telephone

shunya = (
    pynini.string_file(
        get_abs_path("nemo_text_processing.text_normalization.lang.hi.inverse_normalizer", "data/numbers/zero.tsv")
    ).invert()
    | pynini.string_file(
        get_abs_path(
            "nemo_text_processing.text_normalization.lang.hi.inverse_normalizer", "data/telephone/eng_zero.tsv"
        )
    ).invert()
)
digit_without_shunya = (
    pynini.string_file(
        get_abs_path("nemo_text_processing.text_normalization.lang.hi.inverse_normalizer", "data/numbers/digit.tsv")
    ).invert()
    | pynini.string_file(
        get_abs_path(
            "nemo_text_processing.text_normalization.lang.hi.inverse_normalizer", "data/telephone/eng_digit.tsv"
        )
    ).invert()
)
digit = digit_without_shunya | shunya


def get_context(keywords: list):
    keywords = pynini.union(*keywords)

    # Load Hindi digits from TSV files
    hindi_digits = (
        pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.hi.inverse_normalizer", "data/numbers/digit.tsv"
            )
        )
        | pynini.string_file(
            get_abs_path("nemo_text_processing.text_normalization.lang.hi.inverse_normalizer", "data/numbers/zero.tsv")
        )
    ).project("output")

    # Load English digits from TSV files
    english_digits = (
        pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.hi.inverse_normalizer", "data/telephone/eng_digit.tsv"
            )
        )
        | pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.hi.inverse_normalizer", "data/telephone/eng_zero.tsv"
            )
        )
    ).project("output")

    all_digits = hindi_digits | english_digits

    non_digit_char = pynini.difference(NEMO_CHAR, pynini.union(all_digits, NEMO_WHITE_SPACE))
    word = pynini.closure(non_digit_char, 1) + NEMO_WHITE_SPACE
    window = pynini.closure(word, 0, 5)
    before = (keywords + window).optimize()
    after = (window + keywords).optimize()

    return before, after


def generate_context_graph(context_keywords, length):
    context_before, context_after = get_context(context_keywords)
    digits = pynini.closure(digit + pynini.closure(delete_space), length - 1, length - 1) + digit

    graph_after_context = digits + NEMO_WHITE_SPACE + context_after
    graph_before_context = context_before + NEMO_WHITE_SPACE + digits
    graph_without_context = digits

    return (
        pynutil.insert("number_part: \"")
        + (graph_before_context | graph_after_context | graph_without_context)
        + pynutil.insert("\" ")
    ).optimize()


def generate_pincode(context_keywords):
    return generate_context_graph(context_keywords, 6)


def generate_credit(context_keywords):
    return generate_context_graph(context_keywords, 4)


def generate_mobile(context_keywords):
    context_before, context_after = get_context(context_keywords)

    country_code = (
        pynini.cross("प्लस", "+") + pynini.closure(pynini.closure(delete_space) + digit, 2, 2) + NEMO_WHITE_SPACE
    )
    graph_country_code = (
        pynutil.insert("country_code: \"")
        + (context_before + NEMO_WHITE_SPACE) ** (0, 1)
        + country_code
        + pynutil.insert("\" ")
    )

    number_part = (
        digit_without_shunya
        + pynini.closure(delete_space)
        + pynini.closure(digit + pynini.closure(delete_space), 8, 8)
        + digit
    )
    graph_number = (
        pynutil.insert("number_part: \"")
        + number_part
        + pynini.closure(NEMO_WHITE_SPACE + context_after, 0, 1)
        + pynutil.insert("\" ")
    )

    graph = (graph_country_code + graph_number) | graph_number
    return graph.optimize()


def generate_telephone(context_keywords):
    context_before, context_after = get_context(context_keywords)

    landline = (
        shunya + pynini.closure(delete_space) + pynini.closure(digit + pynini.closure(delete_space), 9, 9) + digit
    )
    landline_with_context_before = context_before + NEMO_WHITE_SPACE + landline
    landline_with_context_after = landline + NEMO_WHITE_SPACE + context_after

    return (
        pynutil.insert("number_part: \"")
        + (landline | landline_with_context_before | landline_with_context_after)
        + pynutil.insert("\" ")
    )


class TelephoneFst(Telephone):
    """
    Finite state transducer for classifying telephone numbers, e.g.
    e.g. प्लस इक्यानवे नौ आठ सात छह पांच चार तीन दो एक शून्य => tokens { name: "+९१ ९८७६५ ४३२१०" }
    Args:
        cardinal: CardinalFst
        weight: the grammar's weight in a UnionFst's union
    """

    layout = [["country_code", "number_part"], ["number_part"]]

    def __init__(self, cardinal: TokenFst, weight: float = 0):
        super().__init__(name="telephone", weight=weight)

        # Load context cues from TSV file
        context_cues = pynini.string_file(
            get_abs_path(
                "nemo_text_processing.text_normalization.lang.hi.inverse_normalizer", "data/telephone/context_cues.tsv"
            )
        )

        # Extract keywords for each category
        mobile_keywords = pynini.compose(pynutil.delete("mobile"), context_cues).project("output").optimize()

        landline_keywords = pynini.compose(pynutil.delete("landline"), context_cues).project("output").optimize()

        pincode_keywords = pynini.compose(pynutil.delete("pincode"), context_cues).project("output").optimize()

        credit_keywords = pynini.compose(pynutil.delete("credit"), context_cues).project("output").optimize()

        # Convert FSTs to keyword lists for generate_* functions
        mobile = generate_mobile([mobile_keywords])
        landline = generate_telephone([landline_keywords])
        pincode = generate_pincode([pincode_keywords])
        credit = generate_credit([credit_keywords])

        graph = (
            pynutil.add_weight(mobile, 0.7)
            | pynutil.add_weight(landline, 0.8)
            | pynutil.add_weight(credit, 0.9)
            | pynutil.add_weight(pincode, 1)
        )

        self.final = graph.optimize()
        self.fst = self.add_tokens(self.final)
