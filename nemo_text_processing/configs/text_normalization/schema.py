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

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Entry:
    """
    A grammar: the class graph names and its constructor args, or instead of graph a list of (input, output, left,
    right[, mode]) cdrewrite rules composed in order; and its weight in the tagger's union (taggers only).
    """

    graph: Optional[str] = None
    rules: Optional[List[Any]] = None
    weight: float = 0.0
    args: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Graph:
    taggers: Dict[str, Entry] = field(default_factory=dict)
    verbalizers: Dict[str, Entry] = field(default_factory=dict)


@dataclass
class Config:
    """
    The defaults of a language's TN config (configs/text_normalization/<lang>.yaml): its run keys (cli.py's command
    line); normalizer, the Normalizer's taggers and verbalizers or the path of a config holding them; audio, the same
    for NormalizerWithAudio, whose presence selects it; and final, the sentence-level post-processor. normalizer and
    audio are Any because OmegaConf cannot type a Union of a str and a dataclass.
    """

    deterministic: bool = True
    input_case: str = "cased"
    lm: bool = False
    lang: str = "en"
    text: Optional[str] = None
    input_file: Optional[str] = None
    output_file: Optional[str] = None
    manifest_text_field: str = "text"
    output_field: str = "normalized"
    cache_dir: Optional[str] = None
    overwrite_cache: bool = False
    n_jobs: int = -2
    batch_size: int = 200
    punct_pre_process: bool = False
    punct_post_process: bool = False
    post_process: bool = True
    max_number_of_permutations_per_split: int = 729
    verbose: bool = False
    n_tagged: int = 30
    manifest_asr_pred_field: str = "pred_text"
    cer_threshold: float = -1
    normalizer: Any = None
    audio: Any = None
    final: Optional[Entry] = None
