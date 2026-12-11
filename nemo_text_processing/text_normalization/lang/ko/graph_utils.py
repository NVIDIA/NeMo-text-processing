# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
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

from nemo_text_processing.text_normalization.base.graph_utils import NEMO_WHITE_SPACE, load_labels

NEMO_ALPHA = pynini.union(*[chr(i) for i in range(ord('가'), ord('힣') + 1)]).optimize()


delete_extra_space = pynini.cross(pynini.closure(NEMO_WHITE_SPACE, 1), " ")


# Common string literals; expand as you see fit.


def string_map_cased(input_file: str, input_case: str = "lower_cased"):
    labels = load_labels(input_file)
    whitelist = pynini.string_map(labels).invert().optimize()
    return whitelist
