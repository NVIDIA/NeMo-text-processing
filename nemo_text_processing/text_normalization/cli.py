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

"""
Text normalization from the command line. --lang (or lang=) names the config in configs/text_normalization (default
en), the words that are not a flag or a key=value override are the text, and every config key can be overridden, e.g.:
    python cli.py --lang=en It cost $20 on Jan. 5, 2021 cache_dir=/path/cache
    python cli.py input_file=/path/sentences.txt output_file=/path/normalized.txt
    python cli.py --lang=en_with_audio input_file=/path/manifest.json output_file=/path/out.json n_tagged=30
input_file, when set, is normalized instead of the text.

A config with an audio section (e.g. en_with_audio) builds a NormalizerWithAudio, which provides multiple
normalization options and chooses the one that minimizes CER against the ASR output. Its input is a .json manifest
whose lines have the manifest_text_field ("text") and manifest_asr_pred_field ("pred_text", see
https://github.com/NVIDIA/NeMo/blob/main/examples/asr/transcribe_speech.py on how to transcribe a manifest), e.g.:
    {"text": "In December 2015, ...", "pred_text": "on december two thousand fifteen"}
or text, to see the normalization options without audio.

Set cache_dir to build the .far grammars once and reuse them.
"""

import os
import sys
from time import perf_counter

import hydra
from omegaconf import DictConfig

from nemo_text_processing import logger
from nemo_text_processing.text_normalization.normalize import Normalizer
from nemo_text_processing.text_normalization.normalize_with_audio import NormalizerWithAudio
from nemo_text_processing.text_normalization.utils.data_loader_utils import load_file, write_file


# absolute: run as an installed entry point, hydra reads a relative config_path as a python package
@hydra.main(
    version_base="1.3",
    config_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "configs", "text_normalization"),
    config_name="en",
)
def main(config: DictConfig):
    kwargs = {}
    if "audio" in config:
        if not (config.input_file or "").endswith(".json") and (config.input_file or config.text is None):
            raise ValueError(
                "Provide either path to .json manifest with 'input_file' OR "
                + "an input text with 'text' (for debugging without audio)"
            )
        normalizer = NormalizerWithAudio(config)
        kwargs = {
            "n_tagged": config.n_tagged,
            "asr_pred_field": config.manifest_asr_pred_field,
            "cer_threshold": config.cer_threshold,
        }
    else:
        normalizer = Normalizer(config)
    start_time = perf_counter()
    if not config.input_file:
        output = normalizer.normalize(
            config.text,
            verbose=config.verbose,
            punct_pre_process=config.punct_pre_process,
            punct_post_process=config.punct_post_process,
            **kwargs,
        )
        print("=" * 40)
        print(output)
        print("=" * 40)
    elif config.input_file.endswith(".json"):
        normalizer.normalize_manifest(
            config.input_file,
            n_jobs=config.n_jobs,
            punct_pre_process=config.punct_pre_process,
            punct_post_process=config.punct_post_process,
            batch_size=config.batch_size,
            text_field=config.manifest_text_field,
            output_field=config.output_field,
            output_filename=config.output_file,
            verbose=config.verbose,
            **kwargs,
        )
    else:
        logger.info("Loading data: " + config.input_file)
        data = load_file(config.input_file)

        logger.info("- Data: " + str(len(data)) + " sentences")
        normalizer_prediction = normalizer.normalize_list(
            data,
            verbose=config.verbose,
            punct_pre_process=config.punct_pre_process,
            punct_post_process=config.punct_post_process,
        )
        if config.output_file:
            write_file(config.output_file, normalizer_prediction)
            logger.info(f"- Normalized. Writing out to {config.output_file}")
        else:
            logger.info(normalizer_prediction)

    logger.info(f"Execution time: {perf_counter() - start_time:.02f} sec")


# hydra flags whose value may be the next argument
HYDRA_FLAGS_WITH_VALUE = {
    "--config-path",
    "-cp",
    "--config-name",
    "-cn",
    "--config-dir",
    "-cd",
    "--cfg",
    "-c",
    "--package",
    "-p",
}


def cli():
    """
    Runs main with sys.argv rewritten for hydra: --lang=<lang>, --lang <lang> and lang=<lang> become
    --config-name=<lang>, and the words that are neither a flag, a flag's value nor a key=value override are joined
    into the text override.
    """
    argv, words = [sys.argv[0]], []
    args = iter(sys.argv[1:])
    for arg in args:
        if arg == "--lang":
            argv.append(f"--config-name={next(args)}")
        elif arg.startswith("--lang=") or arg.startswith("lang="):
            argv.append("--config-name=" + arg.split("=", 1)[1])
        elif arg in HYDRA_FLAGS_WITH_VALUE:
            argv += [arg, next(args)]
        elif (arg.startswith("-") and not arg[1:2].isdigit()) or "=" in arg:
            argv.append(arg)
        else:
            words.append(arg)
    if words:
        text = " ".join(words).replace("\\", "\\\\").replace("'", "\\'")
        argv.append(f"text='{text}'")
    sys.argv = argv
    main()


def inverse_cli():
    """
    cli with the configs read from configs/inverse_text_normalization. --config-path, not --config-dir: a
    --config-dir is searched after the primary path, so a TN config of the same name would win.
    """
    sys.argv.insert(
        1,
        "--config-path="
        + os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "..", "configs", "inverse_text_normalization"
        ),
    )
    cli()


if __name__ == "__main__":
    cli()
