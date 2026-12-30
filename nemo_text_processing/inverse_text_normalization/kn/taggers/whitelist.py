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

import os

import pynini

from nemo_text_processing.inverse_text_normalization.kn.graph_utils import GraphFst, convert_space, insert_field
from nemo_text_processing.inverse_text_normalization.kn.utils import get_abs_path


class WhiteListFst(GraphFst):
    """
    Finite state transducer for classifying whitelisted phrases, e.g.
        ಕ್ರಿಸ್ತ ಪೂರ್ವ -> name: "ಕ್ರಿ.ಪೂ."

    This class has the highest priority. The word verbalizer handles its output.

    Args:
        input_file: path to a tsv file, each line is written_form\tspoken_form. Defaults to data/whitelist/whitelist.tsv
    """

    def __init__(self, input_file: str = None):
        super().__init__(name="whitelist", kind="classify")
        if input_file is None:
            input_file = get_abs_path("data/whitelist/whitelist.tsv")
        if not os.path.exists(input_file):
            raise ValueError(f"Whitelist file {input_file} not found")
        whitelist = pynini.string_file(input_file).invert()
        self.fst = insert_field("name", convert_space(whitelist)).optimize()
