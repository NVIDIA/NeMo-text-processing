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

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from nemo_text_processing.configs.text_normalization.schema import Config

CACHE_DIR = None
RUN_AUDIO_BASED_TESTS = False
CONFIG_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "configs", "text_normalization"
)
ITN_CONFIG_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "configs", "inverse_text_normalization"
)


def set_cache_dir(path: str = None):
    """
    Sets cache directory for TN/ITN unittests. Default is None, e.g. no cache during tests.
    """
    global CACHE_DIR
    CACHE_DIR = path


def load_config(name: str, inverse: bool = False, **overrides):
    """
    The TN config configs/text_normalization/<name>.yaml, or with inverse the ITN config
    configs/inverse_text_normalization/<name>.yaml, over the schema and with overrides merged over it, e.g.
    cache_dir=CACHE_DIR. The schema carries the graph classes, so cli.py merges it the same way.
    """
    with initialize_config_dir(
        config_dir=os.path.abspath(ITN_CONFIG_DIR if inverse else CONFIG_DIR), version_base="1.3"
    ):
        return OmegaConf.merge(OmegaConf.structured(Config), compose(config_name=name), overrides)


def set_audio_based_tests(run_audio_based: bool = False):
    """
    Sets audio-based test mode for TN/ITN unittests. Default is False, e.g. audio-based tests will be skipped.
    """
    global RUN_AUDIO_BASED_TESTS
    RUN_AUDIO_BASED_TESTS = run_audio_based


def parse_test_case_file(file_name: str):
    """
    Prepares tests pairs for ITN and TN tests
    """
    test_pairs = []
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", file_name), 'r', encoding='utf-8') as f:
        for line in f:
            components = line.strip("\n").split("~")
            spoken = components[0]

            """
            Some transformations can have multiple correct forms. Instead of
            asserting against a single expected value, we assert that the
            output matches any of the correct forms.

                Example:    200 can be "doscientos" or "doscientas" in Spanish
                Test data:  200~doscientos~doscientas
                Evaluation: ASSERT "doscientos" in ["doscientos", "doscientas"]
            """
            written = components[1] if len(components) == 2 else components[1:]
            test_pairs.append((spoken, written))
    return test_pairs


def get_test_cases_multiple(file_name: str = 'data_text_normalization/en/test_cases_normalize_with_audio.txt'):
    """
    Prepares tests pairs for audio based TN tests
    """
    test_pairs = []
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", file_name), 'r', encoding='utf-8') as f:
        written = None
        normalized_options = []
        for line in f:
            if line.startswith('~'):
                if written:
                    test_pairs.append((written, normalized_options))
                    normalized_options = []
                written = line.strip().replace('~', '')
            else:
                normalized_options.append(line.strip())
    test_pairs.append((written, normalized_options))
    return test_pairs
