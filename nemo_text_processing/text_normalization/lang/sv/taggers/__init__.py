# Copyright (c) 2021, NVIDIA CORPORATION.  All rights reserved.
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

from nemo_text_processing.text_normalization.lang.sv.taggers.abbreviation import AbbreviationFst
from nemo_text_processing.text_normalization.lang.sv.taggers.cardinal import CardinalFst
from nemo_text_processing.text_normalization.lang.sv.taggers.date import DateFst
from nemo_text_processing.text_normalization.lang.sv.taggers.decimal import DecimalFst
from nemo_text_processing.text_normalization.lang.sv.taggers.electronic import ElectronicFst
from nemo_text_processing.text_normalization.lang.sv.taggers.fraction import FractionFst
from nemo_text_processing.text_normalization.lang.sv.taggers.measure import MeasureFst
from nemo_text_processing.text_normalization.lang.sv.taggers.money import MoneyFst
from nemo_text_processing.text_normalization.lang.sv.taggers.ordinal import OrdinalFst
from nemo_text_processing.text_normalization.lang.sv.taggers.telephone import TelephoneFst
from nemo_text_processing.text_normalization.lang.sv.taggers.time import TimeFst
from nemo_text_processing.text_normalization.lang.sv.taggers.whitelist import WhiteListFst
