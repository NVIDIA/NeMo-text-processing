# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# Copyright (c) 2024, DIGITAL UMUGANDA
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


import os
from argparse import ArgumentParser

import pynini
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from nemo_text_processing.text_normalization.base.graph_utils import UnionFst
from nemo_text_processing.text_normalization.normalize import Normalizer

CONFIGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "configs")

# This script exports compiled grammars inside nemo_text_processing into OpenFst finite state archive files
# tokenize_and_classify.far and verbalize.far for production purposes. The grammars are built from
# configs/text_normalization/<language>.yaml or configs/inverse_text_normalization/<language>.yaml, as Normalizer
# builds them.


def export_grammars(output_dir, config):
    """
    Exports tokenize_and_classify and verbalize Fsts as OpenFst finite state archive (FAR) files.

    The post-processor, if any, goes to verbalize/post_process.far, where sparrowhawk_configuration_pp.ascii_proto
    reads it. Sparrowhawk verbalizes one token at a time, so ALL is the verbalizer's union of token verbalizers,
    without the join that strips tokens { } and joins a sentence.

    Args:
        output_dir: directory to export FAR files to. Subdirectories will be created for tagger and verbalizer respectively.
        config: the language config the grammars are built from
    """
    normalizer = Normalizer(config)
    verbalizer = type(normalizer.verbalizer)
    token_verbalizer = type("TokenVerbalizeFst", (verbalizer,), {"join": lambda self, types: types})(
        fst_dict=config.normalizer.verbalizers
    )
    classify = {"TOKENIZE_AND_CLASSIFY": normalizer.tagger.fst}
    verbalize = {"ALL": token_verbalizer.fst, "REDUP": pynini.accep("REDUP")}
    exports = [("classify", "tokenize_and_classify", classify), ("verbalize", "verbalize", verbalize)]
    if normalizer.post_processor is not None:
        exports.append(("verbalize", "post_process", {"POSTPROCESSOR": normalizer.post_processor.fst}))
    for category, name, graphs in exports:
        os.makedirs(os.path.join(output_dir, category), exist_ok=True)
        UnionFst.generator_main(os.path.join(output_dir, category, f"{name}.far"), graphs)


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--output_dir", help="output directory for grammars", required=True, type=str)
    parser.add_argument("--language", help="language: the name of its config", type=str, default="en")
    parser.add_argument(
        "--grammars", help="grammars to be exported", choices=["tn_grammars", "itn_grammars"], type=str, required=True
    )
    parser.add_argument(
        "--input_case", help="input capitalization", choices=["lower_cased", "cased"], default="cased", type=str
    )
    parser.add_argument(
        "--whitelist",
        help="Path to a file with whitelist replacements, replacing the config's whitelist input_file. If None, the "
        "config's file is used.",
        default=None,
        type=lambda x: None if x == "None" else x,
    )
    parser.add_argument("--overwrite_cache", help="set to True to re-create .far grammar files", action="store_true")
    parser.add_argument(
        "--cache_dir",
        help="path to a dir with .far grammar file. Set to None to avoid using cache",
        default=None,
        type=str,
    )
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()

    if args.language == 'ru' and args.grammars == 'tn_grammars':
        raise ValueError('ru TN is non-deterministic only and cannot be deployed in Sparrowhawk.')

    config_dir = os.path.join(
        CONFIGS, "text_normalization" if args.grammars == "tn_grammars" else "inverse_text_normalization"
    )
    if not os.path.exists(os.path.join(config_dir, f"{args.language}.yaml")):
        raise ValueError(f"{args.language} has no {args.grammars} to export.")
    with initialize_config_dir(config_dir=os.path.abspath(config_dir), version_base="1.3"):
        config = compose(config_name=args.language)
    overrides = dict(
        input_case=args.input_case,
        deterministic=True,
        cache_dir=args.cache_dir,
        overwrite_cache=args.overwrite_cache,
    )
    config = OmegaConf.merge(config, {k: v for k, v in overrides.items() if k in config})
    if args.whitelist:
        config.normalizer.taggers.whitelist.args.input_file = args.whitelist

    export_grammars(os.path.join(args.output_dir, f"{args.language}_{args.grammars}_{args.input_case}"), config)
