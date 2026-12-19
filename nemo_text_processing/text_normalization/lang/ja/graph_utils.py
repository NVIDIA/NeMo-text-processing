# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# Copyright 2015 and onwards Google, Inc.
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
    NEMO_DIGIT_ARABIC,
    NEMO_NON_BREAKING_SPACE,
    NEMO_SIGMA,
    NEMO_SPACE,
    NEMO_WHITE_SPACE,
    TOKEN_CLOSE,
    TOKEN_OPEN,
)
from nemo_text_processing.text_normalization.base.graph_utils import VerbalizeFst as BaseVerbalizeFst
from nemo_text_processing.text_normalization.base.graph_utils import delete_space

NEMO_NARROW_NON_BREAK_SPACE = u"\u202f"


NEMO_SPACES_AND_ALHPANUMERICS = pynini.closure(
    NEMO_SIGMA
    | pynini.closure(NEMO_SPACE)
    | pynini.closure(NEMO_NON_BREAKING_SPACE)
    | pynini.closure(NEMO_DIGIT_ARABIC)
    | pynini.closure(NEMO_WHITE_SPACE)
).optimize()


# _v = pynini.union("a", "e", "i", "o", "u")


class VerbalizeFst(BaseVerbalizeFst):
    """
    The verbalizer of ja ITN, with origin/main's ja join: tokens are joined with no space between them.
    """

    def join(self, types: "pynini.FstLike") -> "pynini.FstLike":
        token = (
            pynutil.delete(TOKEN_OPEN)
            + pynini.closure(delete_space)
            + types
            + pynini.closure(delete_space)
            + pynutil.delete(TOKEN_CLOSE)
        )
        return pynini.closure(pynini.closure(delete_space) + token + pynini.closure(delete_space)).optimize()
