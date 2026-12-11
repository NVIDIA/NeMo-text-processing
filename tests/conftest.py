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

"""
Collects every test case file as tests, one per line:
    pytest tests/nemo_text_processing/es/
    pytest tests/nemo_text_processing/es/data_text_normalization/test_cases_cardinal.txt
    pytest tests/nemo_text_processing/es/data_text_normalization/test_cases_cardinal.txt::12
Options: --tn_cache_dir <dir> caches the built grammars, --run_audio_based adds the NormalizerWithAudio checks below.

<lang>/data_text_normalization/ runs Normalizer on the TN config, <lang>/data_inverse_text_normalization/ on the ITN
config.
Every <lang>/ needs a .pytest file saying how to run its test case files. Each section is headed by a run label and
space-separated globs relative to <lang>/, where a bare folder name matches every file in it, e.g.
    [itn data_inverse_text_normalization]
    input_case = lower_cased
    [itn_cased data_inverse_text_normalization]
    input_case = cased
    [itn data_inverse_text_normalization/test_cases_*_cased.txt]
    skip = true
A glob starting with ../ names another language's files, run here under this language's config, e.g.
    [itn_en ../en/data_inverse_text_normalization/test_cases_*_cased.txt]
    input_case = cased
A file runs once per label with a section matching it; that label's matching sections merge in order, later ones
overriding earlier ones, and the label names the tests (::12[itn_cased]) when a file runs under more than one:
    input_case          required; cased or lower_cased
    post_process        the TN config's post_process, default true
    punct_post_process  normalize(punct_post_process=...), default false
    strip               compare after stripping both sides, default false
    audio               pass if the expected text is among NormalizerWithAudio's candidates, default false
    n_tagged            number of NormalizerWithAudio candidates, default 1000
    pleasefixme         comma-separated case numbers to mark pleasefixme (known failures); bare, the whole file
    skip                don't run the file under this label, default false
test_cases_*normalize_with_audio.txt files hold an ~input line followed by one candidate per line; every candidate
must be among NormalizerWithAudio's candidates.
With --run_audio_based, TN cases of languages with a <lang>_with_audio config must also be among NormalizerWithAudio's
candidates.
"""

import configparser
import glob
import os
from fnmatch import fnmatch
from pathlib import Path

import pytest

from nemo_text_processing.text_normalization.normalize import Normalizer
from nemo_text_processing.text_normalization.normalize_with_audio import NormalizerWithAudio

from .nemo_text_processing import utils

ROOT = Path(__file__).parent / "nemo_text_processing"
KINDS = {"data_text_normalization": False, "data_inverse_text_normalization": True}
NORMALIZERS = {}
N_TAGGED = 1000


def pytest_addoption(parser):
    parser.addoption('--cpu', action='store_true', default=True, help="no-op, kept so existing commands still work")
    parser.addoption(
        '--tn_cache_dir',
        type=str,
        default=None,
        help="path to a directory with .far grammars for TN/ITN tests, (DEFAULT: None, i.e. no cache)",
    )
    parser.addoption('--run_audio_based', action='store_true', help="pass this argument to run audio-based TN tests")


def pytest_configure(config):
    config.addinivalue_line("markers", "run_only_on(device): runs the test only on a given device [CPU | GPU]")
    utils.set_cache_dir(config.option.tn_cache_dir)
    utils.set_audio_based_tests(config.option.run_audio_based)


@pytest.fixture(autouse=True)
def run_only_on_device_fixture(request):
    marker = request.node.get_closest_marker('run_only_on')
    if marker and marker.args[0] != "CPU":
        pytest.skip('skipped on this device: CPU')


def pytest_collect_file(parent, file_path):
    if file_path.name == ".pytest":
        return RulesFile.from_parent(parent, path=file_path)
    if (
        file_path.name.startswith("test_cases_")
        and file_path.suffix == ".txt"
        and any(kind in file_path.parts for kind in KINDS)
    ):
        return CaseFile.from_parent(parent, path=file_path)


class RulesFile(pytest.File):
    def collect(self):
        rules = configparser.ConfigParser(interpolation=None, allow_no_value=True)
        rules.read(self.path)
        paths = set()
        for section in rules.sections():
            for g in section.split()[1:]:
                if g.startswith("../"):
                    pattern = os.path.join(self.path.parent, g)
                    pattern = os.path.join(pattern, "test_cases_*.txt") if os.path.isdir(pattern) else pattern
                    paths.update(p for p in glob.glob(pattern) if os.path.basename(p).startswith("test_cases_"))
        for path in sorted(paths):
            yield CaseFile.from_parent(self, path=Path(path), name=os.path.relpath(path, self.path.parent))


class CaseFile(pytest.File):
    def collect(self):
        rel = self.path.relative_to(ROOT)
        lang_dir = self.parent.path.parent if isinstance(self.parent, RulesFile) else ROOT / rel.parts[0]
        lang, kind = lang_dir.name, self.path.parent.name
        rules_path = lang_dir / ".pytest"
        if not rules_path.exists():
            raise FileNotFoundError(f"{rules_path.relative_to(ROOT)} is missing: every language folder needs one")
        rules = configparser.ConfigParser(interpolation=None, allow_no_value=True)
        rules.read(rules_path)
        rel_lang = os.path.relpath(self.path, lang_dir)
        runs = {}
        for section in rules.sections():
            label, *globs = section.split()
            if any(g == os.path.dirname(rel_lang) or fnmatch(rel_lang, g) for g in globs):
                runs.setdefault(label, {}).update(rules[section])
        parser = configparser.ConfigParser(interpolation=None, allow_no_value=True)
        parser.read_dict(runs)
        runs = [parser[label] for label in runs if not parser[label].getboolean("skip", False)]
        multiple = "normalize_with_audio" in self.path.name
        cases = utils.get_test_cases_multiple(str(rel)) if multiple else utils.parse_test_case_file(str(rel))
        for rule in runs:
            pleasefixme = {int(i) for i in (rule.get("pleasefixme") or "").split(",") if i.strip()}
            pleasefixme_all = "pleasefixme" in rule and not pleasefixme
            case_config = (
                lang,
                KINDS[kind],
                rule["input_case"],
                rule.getboolean("post_process", True),
                rule.getboolean("punct_post_process", False),
                rule.getboolean("strip", False),
                rule.getboolean("audio", False) or multiple,
                rule.getint("n_tagged", N_TAGGED),
                multiple,
            )
            for i, (test_input, expected) in enumerate(cases, 1):
                name = str(i) if len(runs) == 1 else f"{i}[{rule.name}]"
                item = CaseItem.from_parent(
                    self, name=name, case_config=case_config, test_input=test_input, expected=expected
                )
                item.add_marker(pytest.mark.run_only_on('CPU'))
                item.add_marker(pytest.mark.unit)
                if pleasefixme_all or i in pleasefixme:
                    item.add_marker(pytest.mark.pleasefixme)
                yield item


class CaseItem(pytest.Item):
    def __init__(self, *, case_config, test_input, expected, **kwargs):
        super().__init__(**kwargs)
        self.case_config = case_config
        self.test_input = test_input
        self.expected = expected

    def runtest(self):
        lang, inverse, input_case, post_process, punct_post_process, strip, audio, n_tagged, multiple = (
            self.case_config
        )
        expected = [self.expected] if isinstance(self.expected, str) else self.expected
        expected = [e.strip() for e in expected] if strip else expected
        if not audio:
            key = (lang, inverse, input_case, post_process)
            if key not in NORMALIZERS:
                overrides = dict(cache_dir=utils.CACHE_DIR, input_case=input_case)
                overrides.update({} if inverse else dict(post_process=post_process))
                NORMALIZERS[key] = Normalizer(utils.load_config(lang, inverse=inverse, **overrides))
            pred = NORMALIZERS[key].normalize(self.test_input, verbose=False, punct_post_process=punct_post_process)
            assert (pred.strip() if strip else pred) in expected
        with_audio = os.path.exists(os.path.join(utils.CONFIG_DIR, f"{lang}_with_audio.yaml"))
        if not inverse and (audio or (utils.RUN_AUDIO_BASED_TESTS and with_audio)):
            key = ("audio", lang, input_case)
            if key not in NORMALIZERS:
                NORMALIZERS[key] = NormalizerWithAudio(
                    utils.load_config(f"{lang}_with_audio", cache_dir=utils.CACHE_DIR, input_case=input_case)
                )
            preds = NORMALIZERS[key].normalize(
                self.test_input, n_tagged=n_tagged, punct_post_process=punct_post_process
            )
            preds = {p.strip() for p in preds} if strip else preds
            if multiple:
                assert set(expected).issubset(preds), f"missing: {set(expected).difference(preds)}"
            else:
                assert any(e in preds for e in expected)

    def reportinfo(self):
        return self.path, 0, f"{self.path.relative_to(ROOT)}::{self.name}: {self.test_input!r}"
