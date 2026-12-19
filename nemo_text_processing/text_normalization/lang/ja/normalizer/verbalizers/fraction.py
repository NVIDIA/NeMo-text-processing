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

from nemo_text_processing.text_normalization.base import Fraction
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_NOT_QUOTE,
    NEMO_SPACE,
    TokenFst,
    delete_double_quote,
    delete_space,
    get_abs_path,
    load_labels,
)


class FractionFst(Fraction):
    """
    Finite state transducer for verbalizing fractionss, e.g.
    tokens { fraction { denominator: "二" numerator: "一"} } ->     1/2
    tokens { fraction { integer: "一" denominator: "四" numerator: "三" } } -> 1と3/4
    tokens { fraction { integer: "1" denominator: "4" numerator: "3" } } -> 一と四分の三
    tokens { fraction { denominator: "√3" numerator: "1" } } -> ルート三分の一
    tokens { fraction { denominator: "1.65" numerator: "50" } } -> 一点六五分の五十
    tokens { fraction { denominator: "二" numerator: "一"} } -> マイナス1/2
    """

    layout = [
        ["denominator", "morphosyntactic_features", "numerator"],
        ["denominator", "numerator"],
        ["integer_part", "denominator", "morphosyntactic_features", "numerator"],
        ["integer_part", "denominator", "numerator"],
        ["negative", "denominator", "morphosyntactic_features", "numerator"],
        ["negative", "denominator", "numerator"],
        ["negative", "integer_part", "denominator", "morphosyntactic_features", "numerator"],
        ["negative", "integer_part", "denominator", "numerator"],
    ]

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="fraction", deterministic=deterministic, weight=weight)

        markers = dict(
            load_labels(
                get_abs_path("nemo_text_processing.text_normalization.lang.ja.normalizer", "data/fraction/marker.tsv")
            )
        )
        fraction_marker = markers["fraction"]
        root_written = markers["root_written"]
        root_spoken = markers["root_spoken"]
        mixed = markers["mixed"]

        denominator_component = (
            pynutil.delete('denominator: "') + pynini.closure(NEMO_NOT_QUOTE - root_written) + delete_double_quote
        )
        numerator_component = (
            pynutil.delete('numerator: "') + pynini.closure(NEMO_NOT_QUOTE - root_written) + delete_double_quote
        )

        # 1/3
        graph_regular_fraction = (
            denominator_component + pynutil.delete(NEMO_SPACE) + pynutil.insert(fraction_marker) + numerator_component
        )

        denominator_component_root = (
            pynutil.delete('denominator: "')
            + pynini.cross(root_written, root_spoken)
            + pynini.closure(NEMO_NOT_QUOTE - root_written)
            + delete_double_quote
        )
        numerator_component_root = (
            pynutil.delete('numerator: "')
            + pynini.cross(root_written, root_spoken)
            + pynini.closure(NEMO_NOT_QUOTE - root_written)
            + delete_double_quote
        )
        # √3/1
        graph_regular_fraction_root = (
            (denominator_component_root | denominator_component)
            + pynutil.delete(NEMO_SPACE)
            + pynutil.insert(fraction_marker)
            + (numerator_component_root | numerator_component)
        )

        # 3分の1
        graph_regular_fraction_char = (
            (denominator_component | denominator_component_root)
            + pynutil.delete(NEMO_SPACE)
            + pynutil.delete('morphosyntactic_features: "')
            + pynini.closure(NEMO_NOT_QUOTE)
            + delete_double_quote
            + pynutil.delete(NEMO_SPACE)
            + (numerator_component | numerator_component_root)
        )

        graph_integer = (
            pynutil.delete("integer_part:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(pynini.cross(root_written, root_spoken), 0, 1)
            + pynini.closure(NEMO_NOT_QUOTE - pynini.union(mixed, root_written))
            + pynutil.insert(mixed)
            + delete_double_quote
        )

        graph_integer_with_char = (
            pynutil.delete("integer_part:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(pynini.cross(root_written, root_spoken), 0, 1)
            + pynini.closure(NEMO_NOT_QUOTE - pynini.union(mixed, root_written))
            + pynini.accep(mixed)
            + delete_double_quote
        )

        graph_regular_integer = (
            (graph_integer | graph_integer_with_char)
            + pynini.closure(delete_space)
            + (graph_regular_fraction | graph_regular_fraction_root | graph_regular_fraction_char)
        )

        optional_sign = (
            pynutil.delete("negative:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE)
            + delete_double_quote
            + pynini.closure(delete_space)
        )

        graph = pynini.closure(optional_sign, 0, 1) + (
            graph_regular_integer | graph_regular_fraction | graph_regular_fraction_root | graph_regular_fraction_char
        )

        # graph = pynini.closure(graph_optional_sign, 0, 1) + graph_fractions

        final_graph = self.delete_tokens(graph)
        self.fst = final_graph.optimize()
