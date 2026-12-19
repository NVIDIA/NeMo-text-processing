# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# Copyright (c) 2024, DIGITAL UMUGANDA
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

from nemo_text_processing.text_normalization.base import Time
from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_SIGMA,
    TokenFst,
    delete_double_quote,
    delete_space,
)


class VerbalizeTimeFst(Time):

    def __init__(self, deterministic: bool = True, weight: float = 0):
        super().__init__(name="time", deterministic=deterministic, weight=weight)
        hour = (
            pynutil.delete("hours:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + NEMO_SIGMA
            + delete_double_quote
            + pynini.closure(delete_space)
            + pynutil.delete("minutes:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + NEMO_SIGMA
            + delete_double_quote
        )

        graph = hour
        delete_tokens = self.delete_tokens(graph)

        self.fst = delete_tokens.optimize()
