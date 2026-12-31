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

import glob
import os

import pynini
import pytest

from nemo_text_processing.inverse_text_normalization.inverse_normalize import InverseNormalizer

from ..utils import CACHE_DIR, parse_test_case_file

CASES = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "data_inverse_text_normalization", "*.txt")))


class TestAmbiguity:
    inverse_normalizer = InverseNormalizer(lang='kn', cache_dir=CACHE_DIR, overwrite_cache=False)

    @pytest.mark.parametrize("name", [os.path.basename(path) for path in CASES])
    @pytest.mark.run_only_on('CPU')
    @pytest.mark.unit
    def test_best_reading_is_unique(self, name):
        """If two readings cost the same, the result depends on the order in which the grammar was compiled"""
        ambiguous = []
        for spoken, _ in parse_test_case_file(f'kn/data_inverse_text_normalization/{name}'):
            readings = pynini.project(pynini.escape(spoken) @ self.inverse_normalizer.tagger.fst, "output")
            best_two = pynini.shortestpath(readings.rmepsilon(), nshortest=2, unique=True)
            costs = sorted(float(weight) for _, _, weight in best_two.paths().items())
            if len(costs) == 2 and costs[1] - costs[0] < 1e-3:
                ambiguous.append(spoken)
        assert not ambiguous
