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

from nemo_text_processing.text_normalization.lang.hi.normalizer.taggers.cardinal import CardinalFst
from nemo_text_processing.text_normalization.lang.hi.normalizer.taggers.date import DateFst
from nemo_text_processing.text_normalization.lang.hi.normalizer.taggers.decimal import DecimalFst
from nemo_text_processing.text_normalization.lang.hi.normalizer.taggers.electronic import ElectronicFst
from nemo_text_processing.text_normalization.lang.hi.normalizer.taggers.fraction import FractionFst
from nemo_text_processing.text_normalization.lang.hi.normalizer.taggers.measure import MeasureFst
from nemo_text_processing.text_normalization.lang.hi.normalizer.taggers.money import MoneyFst
from nemo_text_processing.text_normalization.lang.hi.normalizer.taggers.ordinal import OrdinalFst
from nemo_text_processing.text_normalization.lang.hi.normalizer.taggers.punctuation import PunctuationFst
from nemo_text_processing.text_normalization.lang.hi.normalizer.taggers.roman import RomanFst
from nemo_text_processing.text_normalization.lang.hi.normalizer.taggers.serial import SerialFst
from nemo_text_processing.text_normalization.lang.hi.normalizer.taggers.telephone import TelephoneFst
from nemo_text_processing.text_normalization.lang.hi.normalizer.taggers.time import TimeFst
from nemo_text_processing.text_normalization.lang.hi.normalizer.taggers.whitelist import WhiteListFst
from nemo_text_processing.text_normalization.lang.hi.normalizer.taggers.word import WordFst
