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
One base class per semiotic class, declaring the fields its tag may carry.

fields is the union of every field name the grammars of that class emit or consume, across all of lang/ and
base/, so a language grammar inherits the full set and declares only the subset it uses. Fields that order a tag
rather than carry content -- preserve_order and field_order -- are included where the grammars use them.
"""

from nemo_text_processing.text_normalization.base.graph_utils import TokenFst


class Abbreviation(TokenFst):
    fields = {"value"}


class Address(TokenFst):
    fields = {"name"}


class Cardinal(TokenFst):
    fields = {"counter", "integer", "morphosyntactic_features", "negative", "quantity"}


class Char(TokenFst):
    fields = {"name"}


class Date(TokenFst):
    fields = {
        "day",
        "decade",
        "era",
        "field_order",
        "month",
        "morphosyntactic_features",
        "name",
        "ordinal",
        "preserve_order",
        "range",
        "text",
        "weekday",
        "year",
    }


class Dates(TokenFst):
    fields = {"date"}


class Decimal(TokenFst):
    fields = {
        "field_order",
        "fractional_part",
        "integer_part",
        "morphosyntactic_features",
        "negative",
        "preserve_order",
        "quantity",
    }


class Electronic(TokenFst):
    fields = {
        "domain",
        "field_order",
        "fragment_id",
        "http",
        "https",
        "name",
        "path",
        "preserve_order",
        "protocol",
        "username",
    }


class Fraction(TokenFst):
    fields = {
        "denominator",
        "integer_part",
        "morphosyntactic_features",
        "name",
        "negative",
        "numerator",
        "positive",
        "preserve_order",
        "suffix",
    }


class Integer(TokenFst):
    fields = {"name"}


class Measure(TokenFst):
    fields = {
        "cardinal",
        "decimal",
        "denominator",
        "fraction",
        "fractional_part",
        "integer",
        "integer_part",
        "morphosyntactic_features",
        "negative",
        "numerator",
        "preserve_order",
        "quantity",
        "units",
    }


class Money(TokenFst):
    fields = {
        "currency",
        "currency_maj",
        "currency_major",
        "currency_min",
        "currency_minor",
        "decimal",
        "field_order",
        "fraction_part",
        "fractional_part",
        "integer_part",
        "minor_part",
        "morphosyntactic_features",
        "negative",
        "preserve_order",
        "quantity",
    }


class MoneyRange(TokenFst):
    fields = {"name"}


class Ordinal(TokenFst):
    fields = {"counter", "integer", "morphosyntactic_features", "name", "range", "suffix"}


class Punctuation(TokenFst):
    fields = {"name"}


class Range(TokenFst):
    fields = {"name"}


class Roman(TokenFst):
    fields = {
        "default_cardinal",
        "default_ordinal",
        "integer",
        "key_cardinal",
        "key_the_ordinal",
        "name",
        "preserve_order",
    }


class Serial(TokenFst):
    fields = {"name"}


class Telephone(TokenFst):
    fields = {"country_code", "extension", "name", "number_part", "preserve_order"}


class Time(TokenFst):
    fields = {
        "field_order",
        "hours",
        "minutes",
        "morphosyntactic_features",
        "prefix",
        "preserve_order",
        "seconds",
        "suffix",
        "zone",
    }


class Whitelist(TokenFst):
    fields = {"erhua", "name"}


class Word(TokenFst):
    fields = {"name"}

