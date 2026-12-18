# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# Copyright (c) 2026, Crane AI Labs. All rights reserved.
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

"""
Swahili (sw) file handling: where the word lists are, and loading them into the grammar
settings from graph_utils.
"""
import os

from nemo_text_processing.inverse_text_normalization.bantu.data_loader import load_profile
from nemo_text_processing.inverse_text_normalization.bantu.profile import CardinalProfile
from nemo_text_processing.inverse_text_normalization.sw.graph_utils import SKELETON

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def load() -> CardinalProfile:
    """The full Swahili profile: SKELETON from graph_utils, filled from data/."""
    return load_profile(DATA_DIR, SKELETON)
