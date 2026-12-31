# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
# Copyright 2026 and onwards Google, Inc.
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

import logging
import os

import pynini
from pynini.lib import pynutil

from nemo_text_processing.inverse_text_normalization.kn.graph_utils import (
    MINUS,
    GraphFst,
    delete_extra_space,
    delete_space,
    generator_main,
    insert_field,
)
from nemo_text_processing.inverse_text_normalization.kn.taggers.cardinal import CardinalFst
from nemo_text_processing.inverse_text_normalization.kn.taggers.context import ContextFst
from nemo_text_processing.inverse_text_normalization.kn.taggers.date import DateFst
from nemo_text_processing.inverse_text_normalization.kn.taggers.decimal import DecimalFst
from nemo_text_processing.inverse_text_normalization.kn.taggers.fraction import FractionFst
from nemo_text_processing.inverse_text_normalization.kn.taggers.measure import MeasureFst
from nemo_text_processing.inverse_text_normalization.kn.taggers.money import MoneyFst
from nemo_text_processing.inverse_text_normalization.kn.taggers.ordinal import OrdinalFst
from nemo_text_processing.inverse_text_normalization.kn.taggers.punctuation import PunctuationFst
from nemo_text_processing.inverse_text_normalization.kn.taggers.telephone import TelephoneFst
from nemo_text_processing.inverse_text_normalization.kn.taggers.time import TimeFst
from nemo_text_processing.inverse_text_normalization.kn.taggers.whitelist import WhiteListFst
from nemo_text_processing.inverse_text_normalization.kn.taggers.word import WordFst
from nemo_text_processing.inverse_text_normalization.kn.utils import get_abs_path


class ClassifyFst(GraphFst):
    """
    Final class that composes all other classification grammars. This class can process an entire sentence, that is lower cased.
    For deployment, this grammar will be compiled and exported to OpenFst Finite State Archive (FAR) File.
    More details to deployment at NeMo/tools/text_processing_deployment.

    Args:
        input_case: accepting either "lower_cased" or "cased" input.
        cache_dir: path to a dir with .far grammar file. Set to None to avoid using cache.
        overwrite_cache: set to True to overwrite .far files
        whitelist: path to a file with whitelist replacements
    """

    def __init__(
        self,
        cache_dir: str = None,
        overwrite_cache: bool = False,
        whitelist: str = None,
        input_case: str = None,
    ):
        super().__init__(name="tokenize_and_classify", kind="classify")

        far_file = None
        if cache_dir is not None and cache_dir != "None":
            os.makedirs(cache_dir, exist_ok=True)
            whitelist_name = "" if whitelist is None else "_" + os.path.basename(whitelist)
            far_file = os.path.join(cache_dir, f"kn_itn{whitelist_name}.far")
        if not overwrite_cache and far_file and os.path.exists(far_file):
            self.fst = pynini.Far(far_file, mode="r")["tokenize_and_classify"]
            logging.info(f"ClassifyFst.fst was restored from {far_file}.")
        else:
            logging.info(f"Creating ClassifyFst grammars.")
            cardinal = CardinalFst()
            cardinal_graph = cardinal.fst

            ordinal = OrdinalFst(cardinal)
            ordinal_graph = ordinal.fst
            decimal = DecimalFst(cardinal)
            decimal_graph = decimal.fst
            fraction = FractionFst(cardinal)
            fraction_graph = fraction.fst
            date = DateFst(cardinal)
            date_graph = date.fst
            time = TimeFst(cardinal)
            time_graph = time.fst
            measure = MeasureFst(cardinal, decimal)
            measure_graph = measure.fst
            money = MoneyFst(cardinal, decimal)
            money_graph = money.fst
            context_graph = ContextFst(cardinal, fraction, measure, money, time).fst
            telephone = TelephoneFst(cardinal)
            telephone_graph = telephone.fst
            punct_graph = PunctuationFst().fst
            whitelist_graph = WhiteListFst(input_file=whitelist).fst
            word_graph = WordFst().fst
            # ಒಂದು, ಎರಡು, ಮೂರು kept as words cost as much as a number, so they do not distort the tokens around them
            exceptions_graph = insert_field("name", cardinal.weighted_exceptions)
            # Words that can start a date, time, percentage or negative number cost a bit less than those, so that a number
            # after them is never split: "ಜೂನ್ ಎರಡು ಸಾವಿರ ರೂಪಾಯಿ" is ಜೂನ್ ₹೨೦೦೦, not ಜೂನ್ ೨ ₹೧೦೦೦
            months = pynini.string_file(get_abs_path("data/date/months.tsv")).project("input")
            day_parts = pynini.string_file(get_abs_path("data/time/day_parts.tsv")).project("input")
            percent_words = pynini.string_file(get_abs_path("data/measure/percent_prefix.tsv")).project("input")
            leading_word_graph = insert_field("name", months | day_parts | percent_words | MINUS)

            classify = (
                pynutil.add_weight(cardinal_graph, 1.1)
                | pynutil.add_weight(ordinal_graph, 1.1)
                | pynutil.add_weight(decimal_graph, 1.1)
                | pynutil.add_weight(fraction_graph, 1.1)
                | pynutil.add_weight(date_graph, 1.1)
                | pynutil.add_weight(time_graph, 1.1)
                | pynutil.add_weight(measure_graph, 1.1)
                | pynutil.add_weight(money_graph, 1.1)
                | pynutil.add_weight(telephone_graph, 1.1)
                | pynutil.add_weight(context_graph, 1.1)
                | pynutil.add_weight(exceptions_graph, 1.1)
                | pynutil.add_weight(leading_word_graph, 1.05)
                | pynutil.add_weight(word_graph, 100)
                | pynutil.add_weight(whitelist_graph, 1.01)
            )

            punct = pynutil.insert("tokens { ") + pynutil.add_weight(punct_graph, weight=1.1) + pynutil.insert(" }")
            token = pynutil.insert("tokens { ") + classify + pynutil.insert(" }")
            token_plus_punct = (
                pynini.closure(punct + pynutil.insert(" ")) + token + pynini.closure(pynutil.insert(" ") + punct)
            )

            graph = token_plus_punct + pynini.closure(delete_extra_space + token_plus_punct)
            graph = delete_space + graph + delete_space

            self.fst = graph.optimize()

            if far_file:
                generator_main(far_file, {"tokenize_and_classify": self.fst})
                logging.info(f"ClassifyFst grammars are saved to {far_file}.")
