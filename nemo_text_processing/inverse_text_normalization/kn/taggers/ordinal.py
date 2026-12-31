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

from nemo_text_processing.inverse_text_normalization.kn.graph_utils import (
    NEMO_KN_DIGIT,
    NEMO_KN_LETTER,
    NEMO_SIGMA,
    GraphFst,
    insert_field,
    insert_space,
)
from nemo_text_processing.inverse_text_normalization.kn.utils import get_abs_path


class OrdinalFst(GraphFst):
    """
    Finite state transducer for classifying Kannada ordinals. The suffix is kept as it was spoken, e.g.
        ಇಪ್ಪತ್ತೊಂದನೇ -> ordinal { integer: "೨೧" morphosyntactic_features: "ನೇ" }
        ಮೊದಲನೆಯ -> ordinal { integer: "೧" morphosyntactic_features: "ನೆಯ" }

    Args:
        cardinal: CardinalFst
    """

    def __init__(self, cardinal: GraphFst):
        super().__init__(name="ordinal", kind="classify")

        suffixes = pynini.string_file(get_abs_path("data/ordinals/suffixes.tsv")).project("input")
        first = pynini.string_file(get_abs_path("data/ordinals/first.tsv"))
        scale_endings = pynini.string_file(get_abs_path("data/ordinals/scale_endings.tsv")).project("input")

        # ಐದು + ನೇ -> ಐದನೇ, but scales keep their form: ಸಾವಿರ + ನೇ -> ಸಾವಿರನೇ or ಸಾವಿರದನೇ
        ends_in_scale = (NEMO_SIGMA + scale_endings) @ cardinal.graph_with_genitive
        self.graph_integer = (cardinal.graph_stem | ends_in_scale | first).optimize()
        # ಇಪ್ಪತ್ತೈದನೆಯದು -> ೨೫ನೆಯದು, but ಎರಡನೆಯದಾಗಿ, "secondly", is a word, also in ಐದು ಸಾವಿರ ಎರಡನೆಯದಾಗಿ
        above_nine = cardinal.linked_stem @ self.graph_integer @ (NEMO_KN_DIGIT ** (2, ...))
        self.graph = (
            insert_field("integer", self.graph_integer)
            + insert_space
            + insert_field("morphosyntactic_features", suffixes)
            | insert_field("integer", above_nine)
            + insert_space
            + insert_field("morphosyntactic_features", "ನೆಯ" + pynini.closure(NEMO_KN_LETTER, 1))
        ).optimize()
        self.fst = self.add_tokens(self.graph).optimize()
