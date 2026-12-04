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

import pkgutil
import re
from functools import lru_cache
from pathlib import Path
from typing import List

LANG_RE = re.compile(r"^[a-z]{2}(_[a-z]{2})?$")  # xx or xx_xx


@lru_cache(maxsize=None)
def get_supported_languages(base_dir: Path) -> List[str]:
    """Language subpackages (en, es_en, ...) found next to the calling file."""
    return sorted(
        mod.name
        for mod in pkgutil.iter_modules([str(base_dir)])
        if mod.ispkg and LANG_RE.match(mod.name)
    )