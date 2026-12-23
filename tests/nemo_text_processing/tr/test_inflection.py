# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
# Copyright (c) 2026, Doruk Dumlu.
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

from nemo_text_processing.text_normalization.tr.inflection import inflect_word, surface_forms

# (word, suffix in archiphoneme notation, expected)
INFLECTIONS = [
    ("lira", "(y)A", "liraya"),  # buffer y after a vowel
    ("lira", "DIr", "liradır"),
    ("lira", "(s)I", "lirası"),
    ("lira", "lIk(s)I", "liralığı"),  # the k of -lIk softens before a vowel
    ("kuruş", "DAn", "kuruştan"),  # D -> t after a voiceless consonant
    ("dört", "(y)I", "dördü"),  # dört softens
    ("dört", "DA", "dörtte"),  # but not before a consonant
    ("dört", "(ş)Ar", "dörder"),
    ("iki", "(ş)Ar", "ikişer"),
    ("bir", "(s)I", "biri"),
    ("altı", "DA", "altıda"),
    ("on", "(n)In", "onun"),
    ("kırk", "(y)A", "kırka"),  # a monosyllable does not soften
    ("aralık", "(y)A", "aralığa"),
    ("ocak", "DA", "ocakta"),
    ("buçuk", "lIk", "buçukluk"),
    ("buçuk", "(y)A", "buçuğa"),
    ("doksan", "lArDA", "doksanlarda"),
    ("sterlin", "(y)A", "sterline"),  # front harmony
    ("saat", "(y)I", "saati"),  # front suffix after a back vowel
]


@pytest.mark.run_only_on('CPU')
@pytest.mark.unit
@pytest.mark.parametrize("word,suffix,expected", INFLECTIONS)
def test_inflect_word(word, suffix, expected):
    assert inflect_word(word, suffix) == expected


@pytest.mark.run_only_on('CPU')
@pytest.mark.unit
@pytest.mark.parametrize(
    "written,suffix",
    [
        ("ye", "(y)A"),
        ("e", "(y)A"),
        ("de", "DA"),
        ("te", "DA"),
        ("TE", "DA"),
        ("lık", "lIk"),
        ("si", "(s)I"),
        ("ü", "(y)I"),
    ],
)
def test_surface_forms(written, suffix):
    # how a written suffix is read, whatever word it was written for ("4'de" is read as the locative)
    assert surface_forms()[written] == suffix
