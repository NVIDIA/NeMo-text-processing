# Copyright (c) 2021, NVIDIA CORPORATION.  All rights reserved.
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

from nemo_text_processing.text_normalization.lang.en.taggers.abbreviation import AbbreviationFst
from nemo_text_processing.text_normalization.lang.en.taggers.cardinal import CardinalFst
from nemo_text_processing.text_normalization.lang.en.taggers.date import DateFst
from nemo_text_processing.text_normalization.lang.en.taggers.decimal import DecimalFst
from nemo_text_processing.text_normalization.lang.en.taggers.electronic import ElectronicFst
from nemo_text_processing.text_normalization.lang.en.taggers.fraction import FractionFst
from nemo_text_processing.text_normalization.lang.en.taggers.measure import MeasureFst
from nemo_text_processing.text_normalization.lang.en.taggers.money import MoneyFst
from nemo_text_processing.text_normalization.lang.en.taggers.ordinal import OrdinalFst
from nemo_text_processing.text_normalization.lang.en.taggers.punctuation import PunctuationFst
from nemo_text_processing.text_normalization.lang.en.taggers.range import MoneyRangeFst, RangeFst, TimeDateRangeFst
from nemo_text_processing.text_normalization.lang.en.taggers.roman import RomanFst
from nemo_text_processing.text_normalization.lang.en.taggers.serial import SerialFst
from nemo_text_processing.text_normalization.lang.en.taggers.telephone import TelephoneFst
from nemo_text_processing.text_normalization.lang.en.taggers.time import TimeFst
from nemo_text_processing.text_normalization.lang.en.taggers.whitelist import WhiteListFst
from nemo_text_processing.text_normalization.lang.en.taggers.word import WordFst
