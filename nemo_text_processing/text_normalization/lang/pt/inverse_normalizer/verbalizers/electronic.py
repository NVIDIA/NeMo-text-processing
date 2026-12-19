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
    NEMO_NOT_QUOTE,
    TokenFst,
    delete_double_quote,
    delete_space,
)
from nemo_text_processing.text_normalization.base import Electronic


class ElectronicFst(Electronic):
    """
    Finite state transducer for verbalizing electronic
        e.g. tokens { electronic { username: "cdf1" domain: "abc.edu" } } -> cdf1@abc.edu
        e.g. tokens { electronic { protocol: "www.abc.edu" } } -> www.abc.edu
    """

    layout = [["protocol"], ["username", "domain"]]

    def __init__(self, weight: float = 0):
        super().__init__(name="electronic", weight=weight)
        user_name = (
            pynutil.delete("username:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )
        domain = (
            pynutil.delete("domain:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )

        protocol = (
            pynutil.delete("protocol:")
            + pynini.closure(delete_space)
            + delete_double_quote
            + pynini.closure(NEMO_NOT_QUOTE, 1)
            + delete_double_quote
        )

        graph = user_name + pynini.closure(delete_space) + pynutil.insert("@") + domain
        graph |= protocol
        delete_tokens = self.delete_tokens(graph)
        self.fst = delete_tokens.optimize()
