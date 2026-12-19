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
    layout: Optional[List[List[str]]] = None


@dataclass
class Compress:
    """
    How a graph is represented for decoding. tokenize folds its output labels onto single arcs
    (utils/far_compress.py), which the Normalizer's decoder maps back after the shortest path. prune is how many
    input bytes ahead an arc's target must be able to read before it is followed, 0 for no lookahead.
    """

    tokenize: bool = False
    prune: int = 0


@dataclass
class Graph:
    """
    The Normalizer's graphs: tagger, verbalizer, post_processor and spanner, each the class and args it is built
    with, and the taggers and verbalizers entries the first two are built from (the post-processor's are final). The
    spanner is built from taggers as well, and only when the top-level spanner flag is set. Each one's args.name is
    both its constructor name and the key it is stored under in its .far.
    """

    tagger: Entry = field(
        default_factory=lambda: Entry(
            graph="nemo_text_processing.text_normalization.base.graph_utils.ClassifyFst",
            args={"name": "tokenize_and_classify"},
        )
    )
    verbalizer: Entry = field(
        default_factory=lambda: Entry(
            graph="nemo_text_processing.text_normalization.base.graph_utils.VerbalizeFst", args={"name": "verbalize"}
        )
    )
    post_processor: Entry = field(
        default_factory=lambda: Entry(
            graph="nemo_text_processing.text_normalization.base.graph_utils.PostProcessFst",
            args={"name": "post_process"},
        )
    )
    spanner: Entry = field(
        default_factory=lambda: Entry(
            graph="nemo_text_processing.text_normalization.base.graph_utils.SpannerFst", args={"name": "spanner"}
        )
    )
    taggers: Dict[str, Entry] = field(default_factory=dict)
    verbalizers: Dict[str, Entry] = field(default_factory=dict)


@dataclass
class Config:
    """
    The defaults of a language's TN config (configs/text_normalization/<lang>.yaml): its run keys (cli.py's command
    line); normalizer, the Normalizer's taggers and verbalizers (cli.py reads <lang>.yaml's when empty); audio, the same for NormalizerWithAudio, whose
    presence selects it; and final, the sentence-level post-processor. audio is Any because OmegaConf cannot type a
    Union of a str and a dataclass.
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
    tagger_far: Optional[str] = None
    verbalizer_far: Optional[str] = None
    audio_tagger_far: Optional[str] = None
    audio_verbalizer_far: Optional[str] = None
    compress: Compress = field(default_factory=Compress)
    fuse: bool = False
    spanner: bool = False
    runtime: str = "pynini"
    stream: bool = False
    n_jobs: int = -2
    batch_size: int = 200
    punct_pre_process: bool = False
    punct_post_process: bool = False
    max_number_of_permutations_per_split: int = 729
    verbose: bool = False
    n_tagged: int = 30
    manifest_asr_pred_field: str = "pred_text"
    cer_threshold: float = -1
    normalizer: Graph = field(default_factory=Graph)
    audio: Any = None
    final: Optional[Entry] = None
