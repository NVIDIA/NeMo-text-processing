# Copyright (c) 2024, NVIDIA CORPORATION.  All rights reserved.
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


import functools
import os
import time
from argparse import ArgumentParser
from pathlib import Path

import pynini

import nemo_text_processing
from nemo_text_processing.text_normalization.base import grammar
from nemo_text_processing.text_normalization.base.verbalizers.verbalize import VerbalizeFst as BaseVerbalizeFst
from nemo_text_processing.text_normalization.lang.en.utils.graph_utils import generator_main
from nemo_text_processing.utils.cli import get_supported_languages

ROOT = Path(nemo_text_processing.__file__).resolve().parent

# This script exports compiled grammars inside nemo_text_processing into OpenFst finite state archive files
# tokenize_and_classify.far and verbalize.far for production purposes


def itn_grammars(**kwargs):
    d = {}
    d['classify'] = {
        'TOKENIZE_AND_CLASSIFY': ClassifyFst(
            cache_dir=kwargs["cache_dir"],
            overwrite_cache=kwargs["overwrite_cache"],
            whitelist=kwargs["whitelist"],
            input_case=kwargs["input_case"],
        ).fst
    }
    d['verbalize'] = {'ALL': VerbalizeFst().fst, 'REDUP': pynini.accep("REDUP")}
    if PostProcessingFst is not None:
        d['post_process'] = {'POSTPROCESSOR': PostProcessingFst().fst}
    return d


def tn_grammars(**kwargs):
    d = {}
    d['classify'] = {
        'TOKENIZE_AND_CLASSIFY': ClassifyFst(
            input_case=kwargs["input_case"],
            deterministic=True,
            cache_dir=kwargs["cache_dir"],
            overwrite_cache=kwargs["overwrite_cache"],
            whitelist=kwargs["whitelist"],
        ).fst
    }
    d['verbalize'] = {'ALL': VerbalizeFst(deterministic=True).fst, 'REDUP': pynini.accep("REDUP")}
    if PostProcessingFst is not None:
        d['post_process'] = {'POSTPROCESSOR': PostProcessingFst().fst}
    return d


def export_grammars(output_dir, grammars):
    """
    Exports tokenizer_and_classify and verbalize Fsts as OpenFst finite state archive (FAR) files.

    Args:
        output_dir: directory to export FAR files to. Subdirectories will be created for tagger and verbalizer respectively.
        grammars: grammars to be exported
    """

    for category, graphs in grammars.items():
        out_dir = os.path.join(output_dir, category)
        if category == "post_process":
            out_dir = os.path.join(output_dir, "verbalize")
        if not os.path.exists(out_dir):
            os.makedirs(out_dir)
            time.sleep(1)
        if category == "classify":
            category = "tokenize_and_classify"
        generator_main(f"{out_dir}/{category}.far", graphs)


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--output_dir", help="output directory for grammars", required=True, type=str)
    parser.add_argument(
        "--language",
        help="language",
        choices=sorted(
            set(get_supported_languages(ROOT / "text_normalization" / "lang"))
            | set(get_supported_languages(ROOT / "inverse_text_normalization" / "lang"))
        ),
        type=str,
        default='en',
    )
    parser.add_argument(
        "--grammars", help="grammars to be exported", choices=["tn_grammars", "itn_grammars"], type=str, required=True
    )
    parser.add_argument(
        "--input_case", help="input capitalization", choices=["lower_cased", "cased"], default="cased", type=str
    )
    parser.add_argument(
        "--whitelist",
        help="Path to a file with with whitelist replacements,"
        "e.g., for English whitelist files are stored under inverse_normalization/en/data/whitelist. If None,"
        "the default file will be used.",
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
    
    inverse = args.grammars == "itn_grammars"
    try:
        ClassifyFst = grammar.Tagger.find(args.language, inverse=inverse)
    except NotImplementedError:
        raise ValueError(f"{args.language} has no {args.grammars} to export.")
    if inverse:
        VerbalizeFst = grammar.Grammar.find(args.language, "verbalizers.verbalize", "VerbalizeFst", inverse=inverse)
    else:
        VerbalizeFst = functools.partial(BaseVerbalizeFst, args.language)
    PostProcessingFst = grammar.PostProcessor.find(args.language, inverse=inverse)
   
    output_dir = os.path.join(args.output_dir, f"{args.language}_{args.grammars}_{args.input_case}")
    export_grammars(
        output_dir=output_dir,
        grammars=locals()[args.grammars](
            input_case=args.input_case,
            cache_dir=args.cache_dir,
            overwrite_cache=args.overwrite_cache,
            whitelist=args.whitelist,
        ),
    )
