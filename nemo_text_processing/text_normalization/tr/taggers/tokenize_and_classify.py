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

import os

import pynini
from pynini.lib import pynutil

from nemo_text_processing.text_normalization.en.graph_utils import (
    NEMO_SPACE,
    NEMO_WHITE_SPACE,
    GraphFst,
    delete_extra_space,
    delete_space,
    generator_main,
)
from nemo_text_processing.text_normalization.en.taggers.punctuation import PunctuationFst
from nemo_text_processing.text_normalization.tr.taggers.cardinal import CardinalFst
from nemo_text_processing.text_normalization.tr.taggers.context import ContextFst
from nemo_text_processing.text_normalization.tr.taggers.date import DateFst
from nemo_text_processing.text_normalization.tr.taggers.decimal import DecimalFst
from nemo_text_processing.text_normalization.tr.taggers.fraction import FractionFst
from nemo_text_processing.text_normalization.tr.taggers.measure import MeasureFst
from nemo_text_processing.text_normalization.tr.taggers.money import MoneyFst
from nemo_text_processing.text_normalization.tr.taggers.ordinal import OrdinalFst
from nemo_text_processing.text_normalization.tr.taggers.range import RangeFst
from nemo_text_processing.text_normalization.tr.taggers.serial import SerialFst
from nemo_text_processing.text_normalization.tr.taggers.telephone import TelephoneFst
from nemo_text_processing.text_normalization.tr.taggers.time import TimeFst
from nemo_text_processing.text_normalization.tr.taggers.whitelist import WhiteListFst
from nemo_text_processing.text_normalization.tr.taggers.word import WordFst
from nemo_text_processing.text_normalization.tr.verbalizers.cardinal import CardinalFst as CardinalVerbalizer
from nemo_text_processing.text_normalization.tr.verbalizers.date import DateFst as DateVerbalizer
from nemo_text_processing.text_normalization.tr.verbalizers.decimal import DecimalFst as DecimalVerbalizer
from nemo_text_processing.text_normalization.tr.verbalizers.fraction import FractionFst as FractionVerbalizer
from nemo_text_processing.text_normalization.tr.verbalizers.measure import MeasureFst as MeasureVerbalizer
from nemo_text_processing.text_normalization.tr.verbalizers.ordinal import OrdinalFst as OrdinalVerbalizer
from nemo_text_processing.text_normalization.tr.verbalizers.time import TimeFst as TimeVerbalizer
from nemo_text_processing.utils.logging import logger

# Weights: lower wins. A word token costs 200, so a class that also covers its neighbouring word (ContextFst) still
# wins at 1.1. Among single tokens, the classes at 1.09 beat cardinal and decimal (1.1) on the same input: "05321234567"
# is a phone number, not digits; "19.00" and "14.30'da" are times, not decimals; "1.250,50 TL" is money, not a
# decimal followed by a word. Range and serial (1.1) cover several tokens, whose separate parses cost more.
WEIGHTS = {
    "whitelist": 1.01,
    "time": 1.09,
    "date": 1.09,
    "money": 1.09,
    "measure": 1.09,
    "telephone": 1.09,
    "fraction": 1.1,
    "range": 1.1,
    "serial": 1.1,
    "context": 1.1,
    "decimal": 1.1,
    "ordinal": 1.1,
    "cardinal": 1.1,
    "word": 200,
}


class ClassifyFst(GraphFst):
    """
    Final class that composes all other classification grammars. This class can process an entire sentence.
    For deployment, this grammar will be compiled and exported to OpenFst Finite State Archive (FAR) File.
    More details to deployment at NeMo/tools/text_processing_deployment.

    Only deterministic normalization is implemented: with deterministic=False the grammars give the same single
    reading.

    Args:
        input_case: accepting either "lower_cased" or "cased" input.
        deterministic: if True will provide a single transduction option,
            for False multiple options (used for audio-based normalization)
        cache_dir: path to a dir with .far grammar file. Set to None to avoid using cache.
        overwrite_cache: set to True to overwrite .far files
        whitelist: path to a file with whitelist replacements
    """

    def __init__(
        self,
        input_case: str,
        deterministic: bool = True,
        cache_dir: str = None,
        overwrite_cache: bool = False,
        whitelist: str = None,
    ):
        super().__init__(name="tokenize_and_classify", kind="classify", deterministic=deterministic)
        far_file = None
        if cache_dir is not None and cache_dir != "None":
            os.makedirs(cache_dir, exist_ok=True)
            whitelist_file = os.path.basename(whitelist) if whitelist else ""
            far_file = os.path.join(
                cache_dir,
                f"_{input_case}_tr_tn_{deterministic}_deterministic{whitelist_file}.far",
            )
        if not overwrite_cache and far_file and os.path.exists(far_file):
            self.fst = pynini.Far(far_file, mode="r")["tokenize_and_classify"]
            logger.info(f"ClassifyFst.fst was restored from {far_file}.")
            return

        logger.info("Creating ClassifyFst grammars. This might take some time...")
        d = deterministic
        cardinal = CardinalFst(deterministic=d)
        ordinal = OrdinalFst(cardinal=cardinal, deterministic=d)
        decimal = DecimalFst(cardinal=cardinal, deterministic=d)
        fraction = FractionFst(cardinal=cardinal, deterministic=d)
        measure = MeasureFst(cardinal=cardinal, decimal=decimal, fraction=fraction, deterministic=d)
        date = DateFst(cardinal=cardinal, deterministic=d)
        time = TimeFst(cardinal=cardinal, deterministic=d)
        money = MoneyFst(cardinal=cardinal, deterministic=d)
        telephone = TelephoneFst(cardinal=cardinal, deterministic=d)
        whitelist_graph = WhiteListFst(input_case=input_case, deterministic=d, input_file=whitelist)
        word = WordFst(deterministic=d)

        # the classes that read their neighbours use the other classes' readings (tagger @ verbalizer)
        cardinal_v, decimal_v = CardinalVerbalizer(deterministic=d), DecimalVerbalizer(deterministic=d)
        fraction_v, time_v = FractionVerbalizer(deterministic=d), TimeVerbalizer(deterministic=d)
        measure_v = MeasureVerbalizer(cardinal=cardinal_v, decimal=decimal_v, fraction=fraction_v, deterministic=d)
        ordinal_v = OrdinalVerbalizer(deterministic=d)
        composed = {
            "cardinal": cardinal.fst @ cardinal_v.fst,
            "decimal": decimal.fst @ decimal_v.fst,
            "date": date.fst @ DateVerbalizer(deterministic=d).fst,
            "time": time.fst @ time_v.fst,
            "time_in_context": time.add_tokens(time.dot_in_context | time.colon) @ time_v.fst,
            "ordinal_dot": ordinal.fst_dot @ ordinal_v.fst,
            "ordinal_roman": ordinal.fst_roman_dot @ ordinal_v.fst,
            "speed_after_per_word": measure.speeds_after_per_word @ measure_v.fst,
        }
        range_graph = RangeFst(measure.units, composed, deterministic=d)
        serial = SerialFst(cardinal, deterministic=d)
        context = ContextFst(composed, cardinal, input_case, deterministic=d)

        classes = {
            "whitelist": whitelist_graph.fst,
            "time": time.fst,
            "date": date.fst,
            "money": money.fst,
            "measure": measure.fst,
            "telephone": telephone.fst,
            "fraction": fraction.fst,
            "range": range_graph.fst,
            "serial": serial.fst,
            "context": context.fst,
            "decimal": decimal.fst,
            "ordinal": ordinal.fst,
            "cardinal": cardinal.fst,
            "word": word.fst,
        }
        classify = pynini.union(*[pynutil.add_weight(fst, WEIGHTS[name]) for name, fst in classes.items()])

        punct = pynutil.insert("tokens { ") + pynutil.add_weight(PunctuationFst(deterministic=d).fst, 2.1)
        punct += pynutil.insert(" }")
        punct = pynini.closure(
            pynini.compose(pynini.closure(NEMO_WHITE_SPACE, 1), delete_extra_space)
            | (pynutil.insert(NEMO_SPACE) + punct),
            1,
        )
        token = pynutil.insert("tokens { ") + classify + pynutil.insert(" }")
        token_plus_punct = (
            pynini.closure(punct + pynutil.insert(NEMO_SPACE))
            + token
            + pynini.closure(pynutil.insert(NEMO_SPACE) + punct)
        )
        graph = token_plus_punct + pynini.closure(
            (
                pynini.compose(pynini.closure(NEMO_WHITE_SPACE, 1), delete_extra_space)
                | (pynutil.insert(NEMO_SPACE) + punct + pynutil.insert(NEMO_SPACE))
            )
            + token_plus_punct
        )
        graph = delete_space + graph + delete_space
        graph |= punct
        self.fst = graph.optimize()

        if far_file:
            generator_main(far_file, {"tokenize_and_classify": self.fst})
            logger.info(f"ClassifyFst grammars are saved to {far_file}.")
