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
from pynini.lib import pynutil

from nemo_text_processing.inverse_text_normalization.de.graph_utils import NEMO_DIGIT, GraphFst, insert_space
from nemo_text_processing.inverse_text_normalization.de.utils import get_abs_path


class TelephoneFst(GraphFst):
    """
    Finite state transducer for classifying German telephone numbers according to DIN 5008,
    as well as IP addresses and credit card numbers.
        e.g. eins eins zwei -> telephone { number_part: "112" }
        e.g. null acht neun eins zwei drei vier fünf sechs -> telephone { number_part: "089 123456" }
        e.g. null eins acht null zwei eins zwei drei vier fünf sechs -> telephone { number_part: "0180 2 123456" }
        e.g. plus vier neun drei null eins zwei drei -> telephone { country_code: "+49" number_part: "30 123" }
        e.g. null acht neun eins zwei drei durchwahl zwei vier -> telephone { number_part: "089 123" extension: "-24" }
        e.g. eins neun zwei punkt eins sechs acht punkt null punkt eins -> telephone { number_part: "192.168.0.1" }
        e.g. vier eins eins eins eins eins eins eins eins eins eins eins eins eins eins eins -> telephone { number_part: "4111 1111 1111 1111" }

    Args:
        cardinal: CardinalFst
    """

    def __init__(self, cardinal: GraphFst):
        super().__init__(name="telephone", kind="classify")

        delete_space_char = pynutil.delete(" ")

        graph_zero = pynini.string_file(get_abs_path("data/numbers/zero.tsv"))
        graph_single_digits = cardinal.digits
        graph_double_digits = cardinal.graph_double_digits
        graph_three_digits = pynini.compose(
            cardinal.graph_hundred_component_at_least_one_none_zero_digit, NEMO_DIGIT**3
        )

        digit = graph_single_digits | graph_zero
        chunk = digit | graph_double_digits | graph_three_digits
        digit_string = (chunk + pynini.closure(delete_space_char + chunk)).optimize()
        single_digit_string = (digit + pynini.closure(delete_space_char + digit)).optimize()

        area_codes = pynini.string_file(get_abs_path("data/telephone/area_codes.tsv"))  # without leading 0
        country_codes = pynini.string_file(get_abs_path("data/telephone/country_codes.tsv"))
        short_numbers = pynini.string_file(get_abs_path("data/telephone/short_numbers.tsv"))
        mobile_codes = pynini.string_file(get_abs_path("data/telephone/mobile_codes.tsv"))
        service_codes = pynini.string_file(get_abs_path("data/telephone/service_codes.tsv"))
        service_codes_plain = pynini.string_file(get_abs_path("data/telephone/service_codes_plain.tsv"))
        symbol_words = pynini.string_file(get_abs_path("data/telephone/symbol_words.tsv"))

        # 02129 (Haan) starts with 0212 (Solingen): a cheap digit makes the longest Vorwahl win
        area_code = pynini.compose(area_codes, pynini.closure(pynutil.add_weight(NEMO_DIGIT, -0.01), 1))

        landline = area_code + insert_space + NEMO_DIGIT ** (3, 11)
        mobile = mobile_codes + insert_space + NEMO_DIGIT ** (7, 8)
        # Sondernummern: the digit after the code shows the tariff, e.g. 0180 2 123456
        service_tariff = service_codes + insert_space + NEMO_DIGIT + insert_space + NEMO_DIGIT ** (5, 8)
        service_plain = service_codes_plain + insert_space + NEMO_DIGIT ** (6, 8)
        national_body = landline | mobile | service_tariff | service_plain

        # unknown area code: keep the number in one piece instead of guessing the split
        national_fallback = pynutil.add_weight(pynini.difference(NEMO_DIGIT, "0") + NEMO_DIGIT ** (5, 13), 1.0)

        dot = pynini.compose(symbol_words, pynini.accep("."))
        plus = pynini.compose(symbol_words, pynini.accep("+"))
        quote = pynutil.insert('"')
        open_number_part = pynutil.insert('number_part: "')

        national = open_number_part + pynini.accep("0") + (national_body | national_fallback) + quote

        international_prefix = pynini.accep("+") | pynini.cross("00", "+")
        germany = (
            pynini.accep("49")
            + quote
            + insert_space
            + open_number_part
            + pynutil.delete("0").ques
            + (national_body | national_fallback)
            + quote
        )
        other_country = (
            pynini.difference(country_codes, pynini.accep("49"))
            + quote
            + insert_space
            + open_number_part
            + NEMO_DIGIT ** (4, 14)
            + quote
        )
        international = pynutil.insert('country_code: "') + international_prefix + (germany | other_country)

        spoken_number = (plus + delete_space_char).ques + digit_string
        graph_number = pynini.compose(spoken_number, national | international)

        graph_short = open_number_part + pynini.compose(single_digit_string, short_numbers) + quote

        extension_words = pynini.string_file(get_abs_path("data/telephone/extension_words.tsv"))
        graph_extension = (
            delete_space_char
            + insert_space
            + pynutil.insert('extension: "')
            + extension_words
            + delete_space_char
            + pynini.compose(digit_string, NEMO_DIGIT ** (1, 5))
            + quote
        )

        ip_octet = pynini.compose(digit_string, NEMO_DIGIT ** (1, 3))
        ip_graph = ip_octet + (delete_space_char + dot + delete_space_char + ip_octet) ** 3
        graph_ip = open_number_part + ip_graph + quote

        four_digits = insert_space + NEMO_DIGIT**4
        credit_card = pynini.compose(digit_string, NEMO_DIGIT**4 + four_digits + four_digits + four_digits)
        credit_card |= pynini.compose(
            digit_string, NEMO_DIGIT**4 + insert_space + NEMO_DIGIT**6 + insert_space + NEMO_DIGIT**5
        )
        graph_credit_card = open_number_part + credit_card + quote

        graph_telephone = (graph_number + graph_extension.ques) | graph_short | graph_ip | graph_credit_card

        final_graph = self.add_tokens(graph_telephone.optimize())
        self.fst = final_graph.optimize()
