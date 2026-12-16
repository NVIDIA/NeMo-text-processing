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
Swahili (sw) on the shared Bantu kernel.

The word lists are in data/; this file holds the shape of the grammar: noun classes,
the word for ten, the join word, places and counted scales.

What Swahili needs from the kernel:
- number words agree with the noun before them, but only 1-5 and 8: watu wawili,
  vitabu viwili, nyumba mbili = 2, while 6, 7, 9 and 10 never change
- one join word, "na", for teens and for every larger part (kumi na mbili = 12,
  mia mbili na hamsini = 250); "na" is also the ordinary word "and"
- scale words come before their count: mia mbili = 200, elfu tano = 5,000
- elfu (thousand), laki (hundred thousand) and milioni take a whole number as their
  count, so elfu kumi na mbili is 12 x 1,000
- from the hundreds up, "na" may be left out: mia mbili hamsini = 250
- the country may be named before or after the amount: shilingi za kenya elfu tano,
  shilingi elfu tano za kenya, shilingi elfu tano ya kenya = 5,000 KES
"""
import os

from nemo_text_processing.inverse_text_normalization.bantu.data_loader import load_profile
from nemo_text_processing.inverse_text_normalization.bantu.profile import (
    CardinalProfile,
    CountedScale,
    NounContext,
    Place,
)

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def _scale(word: str, power: int, smallest_remainder_power: int = 1) -> CountedScale:
    """elfu, laki or milioni followed by its count. Alone, the word means one of it.

    Swahili has one form of each scale word: singular and plural, counting a noun or not.
    The count has the forms of class 10 (mbili, tatu, ...) whatever is being counted.
    """
    return CountedScale(
        singular=word,
        singular_count="moja",
        plural=word,
        power=power,
        count_class="10",
        tens=(),
        remainder_class="10",
        counting_plural=word,
        counting_ones=(f"{word} moja", word),
        after_counted_nouns=True,
        smallest_remainder_power=smallest_remainder_power,
    )


def _plural(class_id: str, noun: str) -> NounContext:
    return NounContext(class_id, noun, (), ())


def _singular(class_id: str, noun: str) -> NounContext:
    return NounContext(class_id, noun, (), (), compounds=False)


SKELETON = CardinalProfile(
    language="sw",
    # One example noun per class; the number words for each class are in data/numbers/units.tsv.
    contexts=(
        _singular("1", "mtu"),
        _plural("2", "watu"),
        _singular("3", "mti"),
        _plural("4", "miti"),
        _singular("7", "kitabu"),
        _plural("8", "vitabu"),
        _singular("9", "nyumba"),
        _plural("10", "nyumba"),
        # Kenya, Tanzania and Uganda all say "shilingi". Without the country, shilingi and dola are
        # counted like any noun (shilingi 5,000), so no currency code is guessed; the phrases that
        # name the country are in data/money/currency.tsv.
        _singular("9", "shilingi"),
        _plural("10", "shilingi"),
        _singular("9", "dola"),
        _plural("10", "dola"),
    ),
    ten="kumi",
    teen_join=" na ",
    places=(
        Place(1, (), " na "),
        Place(2, (), " na "),
        Place(3, (), " na "),
        # Only "kumi elfu" (ten thousand, count first). Speakers use this order for 10,002,
        # kumi elfu na mbili, because elfu kumi na mbili is read as 12,000.
        Place(4, (), " na "),
    ),
    exact_boundaries=(),
    roles=(),
    max_value=999_999_999,
    # After laki and milioni, an amount below 1,000 is left unread: laki moja na sitini is said
    # for 160,000 (the thousand is understood), so 100,060 would be wrong.
    counted_scales=(_scale("elfu", 3), _scale("laki", 5, 3), _scale("milioni", 6, 3)),
    optional_group_join=True,
)


def load() -> CardinalProfile:
    """The full Swahili profile: the skeleton above filled from data/."""
    return load_profile(DATA_DIR, SKELETON)
