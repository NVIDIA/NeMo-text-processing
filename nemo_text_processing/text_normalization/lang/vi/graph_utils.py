# Copyright (c) 2025, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

from nemo_text_processing.text_normalization.base.graph_utils import NEMO_NOT_QUOTE, NEMO_WHITE_SPACE, delete_space

NEMO_COMMA = ","
NEMO_COMMA_VI = "phẩy"

delete_extra_space = pynini.cross(pynini.closure(NEMO_WHITE_SPACE, 1), " ")

quoted_text = pynini.closure(NEMO_NOT_QUOTE)


def extract_field(field_name):
    return pynutil.delete(f"{field_name}:") + delete_space + pynutil.delete("\"") + quoted_text + pynutil.delete("\"")


def extract_wrapper_content(wrapper_type: str, content_graph):
    """Helper to extract content from wrapper like 'decimal { ... }'"""
    return pynutil.delete(f"{wrapper_type} {{") + delete_space + content_graph + delete_space + pynutil.delete("}")
