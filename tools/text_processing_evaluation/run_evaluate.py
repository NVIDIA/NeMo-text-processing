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

import importlib
import importlib.util
import os
from argparse import ArgumentParser

from omegaconf import OmegaConf

from nemo_text_processing.text_normalization.normalize import Normalizer
from nemo_text_processing.text_normalization.utils.data_loader_utils import (
    evaluate,
    known_types,
    load_files,
    training_data_to_sentences,
    training_data_to_tokens,
)

'''
Runs Evaluation on data in the format of : <semiotic class>\t<unnormalized text>\t<`self` if trivial class or normalized text>
like the Google text normalization data https://www.kaggle.com/richardwilliamsproat/text-normalization-for-english-russian-and-polish
--inverse evaluates inverse text normalization: the normalized text is the input and the unnormalized text the label.
'''


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--input", help="input file path", type=str)
    parser.add_argument("--lang", help="config name in configs/(inverse_)text_normalization", default="en", type=str)
    parser.add_argument("--inverse", action='store_true', help="evaluate inverse text normalization")
    parser.add_argument(
        "--input_case", help="input capitalization, defaults to the config's", choices=["lower_cased", "cased"]
    )
    parser.add_argument("--output_case", help="lower-case the data for --inverse", choices=["lower_cased", "cased"])
    parser.add_argument(
        "--cat",
        dest="category",
        help="focus on class only (" + ", ".join(known_types) + ")",
        type=str,
        default=None,
        choices=known_types,
    )
    parser.add_argument("--filter", action='store_true', help="clean data for (inverse) normalization purposes")
    return parser.parse_args()


if __name__ == "__main__":
    # Example usage:
    # python run_evaluate.py --input=<INPUT> --cat=<CATEGORY> --filter [--inverse]
    args = parse_args()
    task = "inverse_text_normalization" if args.inverse else "text_normalization"
    config = OmegaConf.load(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "configs", task, f"{args.lang}.yaml")
    )
    if args.input_case:
        config.input_case = args.input_case
    normalizer = Normalizer(config)
    name = "Denormalization" if args.inverse else "Normalization"

    print("Loading training data: " + args.input)
    to_lower = (args.output_case if args.inverse else config.input_case) == "lower_cased"
    training_data = load_files([args.input], to_lower=to_lower)

    if args.filter:
        clean = f"nemo_text_processing.text_normalization.lang.{args.lang}.clean_eval_data"
        if importlib.util.find_spec(clean) is None:
            raise ValueError(f"--filter is not available for {args.lang}: no clean_eval_data module.")
        filter_loaded_data = importlib.import_module(clean).filter_loaded_data
        training_data = filter_loaded_data(training_data)

    if args.category is None:
        print("Sentence level evaluation...")
        sentences_un_normalized, sentences_normalized, _ = training_data_to_sentences(training_data)
        sentences_input, sentences_label = sentences_un_normalized, sentences_normalized
        if args.inverse:
            sentences_input, sentences_label = sentences_normalized, sentences_un_normalized
        print("- Data: " + str(len(sentences_label)) + " sentences")
        sentences_prediction = normalizer.normalize_list(sentences_input)
        with open('result.log', 'w') as ofp:
            for inp, out in zip(sentences_label, sentences_prediction):
                ofp.write(f'{inp==out}; {inp}\t{out}\n')
        print("- Normalized. Evaluating...")
        sentences_accuracy = evaluate(preds=sentences_prediction, labels=sentences_label, input=sentences_input)
        print("- Accuracy: " + str(sentences_accuracy))

    print("Token level evaluation...")
    tokens_per_type = training_data_to_tokens(training_data, category=args.category)
    token_accuracy = {}
    for token_type in tokens_per_type:
        print("- Token type: " + token_type)
        tokens_un_normalized, tokens_normalized = tokens_per_type[token_type]
        tokens_input, tokens_label = tokens_un_normalized, tokens_normalized
        if args.inverse:
            tokens_input, tokens_label = tokens_normalized, tokens_un_normalized
        print("  - Data: " + str(len(tokens_label)) + " tokens")
        tokens_prediction = normalizer.normalize_list(tokens_input)
        print("  - Denormalized. Evaluating...")
        token_accuracy[token_type] = evaluate(preds=tokens_prediction, labels=tokens_label, input=tokens_input)
        print("  - Accuracy: " + str(token_accuracy[token_type]))
    token_count_per_type = {token_type: len(tokens_per_type[token_type][0]) for token_type in tokens_per_type}
    token_weighted_accuracy = [
        token_count_per_type[token_type] * accuracy for token_type, accuracy in token_accuracy.items()
    ]
    print("- Accuracy: " + str(sum(token_weighted_accuracy) / sum(token_count_per_type.values())))
    print(" - Total: " + str(sum(token_count_per_type.values())), '\n')

    for token_type in token_accuracy:
        if token_type not in known_types:
            raise ValueError("Unexpected token type: " + token_type)

    if args.category is None:
        c1 = ['Class', 'sent level'] + known_types
        c2 = ['Num Tokens', len(sentences_normalized)] + [
            token_count_per_type[known_type] if known_type in tokens_per_type else '0' for known_type in known_types
        ]
        c3 = [name, sentences_accuracy] + [
            token_accuracy[known_type] if known_type in token_accuracy else '0' for known_type in known_types
        ]

        for i in range(len(c1)):
            print(f'{str(c1[i]):10s} | {str(c2[i]):10s} | {str(c3[i]):5s}')
    else:
        print(f'numbers\t{token_count_per_type[args.category]}')
        print(f'{name}\t{token_accuracy[args.category]}')
