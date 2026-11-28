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

from nemo_text_processing.text_normalization.en.graph_utils import NEMO_SIGMA, GraphFst
from nemo_text_processing.text_normalization.en.utils import load_labels
from nemo_text_processing.text_normalization.tr.graph_utils import attach_suffix
from nemo_text_processing.text_normalization.tr.utils import get_abs_path


def turkish_lower(text: str) -> str:
    """Lower-cases with the Turkish dotted and dotless i: "İ" -> "i", "I" -> "ı"."""
    return text.replace("İ", "i").replace("I", "ı").lower()


class WhiteListFst(GraphFst):
    """
    Finite state transducer for classifying whitelist, e.g.
        "Dr." -> tokens { name: "doktor" }
        "vb." -> tokens { name: "ve" } tokens { name: "benzeri" }
    This class has highest priority among all classifier grammars. Whitelisted tokens are defined and loaded from
    "data/whitelist.tsv".

    Args:
        input_case: accepting either "lower_cased" or "cased" input.
        deterministic: if True will provide a single transduction option,
            for False multiple options (used for audio-based normalization)
        input_file: path to a file with whitelist replacements
    """

    def __init__(self, input_case: str, deterministic: bool = True, input_file: str = None):
        super().__init__(name="whitelist", kind="classify", deterministic=deterministic)

        def _get_whitelist_graph(input_case, file):
            whitelist = load_labels(file)
            if input_case == "lower_cased":
                whitelist = [[turkish_lower(x[0])] + x[1:] for x in whitelist]
            return pynini.string_map(whitelist)

        graph = _get_whitelist_graph(input_case, get_abs_path("data/whitelist.tsv"))
        if input_file:
            graph = _get_whitelist_graph(input_case, input_file)

        # a currency code on its own, after a scale word: "3,7 milyar TL'ye" -> "... milyar liraya"
        codes = [
            (code, major) for code, major, _ in load_labels(get_abs_path("data/money/currency.tsv")) if code.isalpha()
        ]
        codes += [(code.lower(), major) for code, major in codes]
        currency = pynini.string_map(codes)
        graph |= currency | attach_suffix(currency)

        # A multi-word expansion becomes one name token per word ("vb." -> "ve", "benzeri"). Sparrowhawk prints a name
        # token as it is, so a non-breaking space (convert_space) would stay in its output.
        split_words = pynini.cdrewrite(pynini.cross(" ", '" } tokens { name: "'), "", "", NEMO_SIGMA)
        self.graph = (graph @ split_words).optimize()
        self.fst = (pynutil.insert('name: "') + self.graph + pynutil.insert('"')).optimize()
