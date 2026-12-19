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

import pytest
from parameterized import parameterized
from pynini.lib import rewrite

from nemo_text_processing.text_normalization.normalize import Normalizer

from ..utils import CACHE_DIR, load_config


class TestFraction:

    normalizer = Normalizer(load_config("vi", cache_dir=CACHE_DIR))

    @parameterized.expand(
        [
            ("1/4", "một phần tư"),
            ("3/4", "ba phần tư"),
            ("-3/4", "âm ba phần tư"),
            ("5 1/4", "năm và một phần tư"),
            ("3/4m", "ba phần tư mét"),
            ("1/3", "một phần ba"),
        ]
    )
    @pytest.mark.run_only_on('CPU')
    @pytest.mark.unit
    def test_norm_unique_exception(self, test_input, expected):
        # A plain shortest path can hide ties that another decoder resolves differently.
        tagged = rewrite.one_top_rewrite(test_input, self.normalizer.tagger.fst)
        assert rewrite.one_top_rewrite(tagged, self.normalizer.verbalizer.fst) == expected
