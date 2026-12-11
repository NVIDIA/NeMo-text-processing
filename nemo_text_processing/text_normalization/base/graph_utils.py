# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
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

import csv
import importlib
import json
import os
import string
import time
from typing import Dict

import pynini
from omegaconf import DictConfig, ListConfig, OmegaConf
from pynini.export import export
from pynini.lib import byte, pynutil, utf8

from nemo_text_processing import logger

NEMO_CHAR = utf8.VALID_UTF8_CHAR

NEMO_DIGIT_ARABIC = byte.DIGIT
NEMO_DIGIT_DEVANAGARI = pynini.union(*"०१२३४५६७८९").optimize()
NEMO_LOWER = pynini.union(*string.ascii_lowercase).optimize()
NEMO_UPPER = pynini.union(*string.ascii_uppercase).optimize()
NEMO_ALPHA = pynini.union(NEMO_LOWER, NEMO_UPPER).optimize()
NEMO_ALNUM = pynini.union(NEMO_DIGIT_ARABIC, NEMO_ALPHA).optimize()
NEMO_HEX = pynini.union(*string.hexdigits).optimize()
NEMO_NON_BREAKING_SPACE = u"\u00a0"
NEMO_SPACE = " "
NEMO_WHITE_SPACE = pynini.union(" ", "\t", "\n", "\r", u"\u00a0").optimize()
NEMO_NOT_SPACE = pynini.difference(NEMO_CHAR, NEMO_WHITE_SPACE).optimize()
NEMO_NOT_QUOTE = pynini.difference(NEMO_CHAR, r'"').optimize()

NEMO_PUNCT = pynini.union(*map(pynini.escape, string.punctuation)).optimize()
NEMO_GRAPH = pynini.union(NEMO_ALNUM, NEMO_PUNCT).optimize()

NEMO_SIGMA = pynini.closure(NEMO_CHAR)

MIN_NEG_WEIGHT = -0.0001
MIN_POS_WEIGHT = 0.0001

delete_space = pynutil.delete(NEMO_WHITE_SPACE)
delete_zero_or_one_space = pynutil.delete(pynini.closure(NEMO_WHITE_SPACE, 0, 1))
insert_space = pynutil.insert(NEMO_SPACE)
delete_double_quote = pynutil.delete('"')
delete_hyphen = pynutil.delete(pynini.closure("-", 0, 1))
insert_hyphen = pynutil.insert("-")
delete_extra_space = pynini.cross(pynini.closure(NEMO_WHITE_SPACE, 1), NEMO_SPACE)
convert_space = pynini.cdrewrite(pynini.cross(NEMO_SPACE, NEMO_NON_BREAKING_SPACE), "", "", NEMO_SIGMA)
flop_digits = pynini.union(*"23456789") + pynini.union(*"123456789")

TO_LOWER = pynini.union(*[pynini.cross(x, y) for x, y in zip(string.ascii_uppercase, string.ascii_lowercase)])
TO_UPPER = pynini.invert(TO_LOWER)
INPUT_CASED = "cased"
INPUT_LOWER_CASED = "lower_cased"


class PostInit(type):
    """Calls __post_init__ once __init__, the whole subclass chain of it, has returned."""

    def __call__(cls, *args, **kwargs):
        self = super().__call__(*args, **kwargs)
        self.__post_init__()
        return self


class GraphFst(metaclass=PostInit):
    """
    A grammar whose fst is restored from a .far cache in which it is stored under name (see load_cache), else None
    for the subclass to build in its __init__; once __init__ returns, a built fst is written to far_file, if given,
    with config beside it under __config__.

    Args:
        name: the grammar's name, under which it is stored in the .far cache
        far_file: path of the .far cache. None for no cache.
        overwrite_cache: rebuild and rewrite far_file even if it exists
        config: what the fst is built from, as plain JSON-serializable values; a cache built from a different config
            is rebuilt
    """

    def __init__(self, name: str, far_file: str = None, overwrite_cache: bool = False, config=None):
        self.name = name
        self.config = json.dumps(config, sort_keys=True, default=str)
        self.fst = self.load_cache(far_file, overwrite_cache)
        self.far_file = None if self.fst is not None else far_file

    def __post_init__(self):
        self.write_cache(self.far_file)

    @property
    def fst(self) -> "pynini.FstLike":
        return self._fst

    @fst.setter
    def fst(self, fst):
        self._fst = fst

    @staticmethod
    def generator_main(file_name: str, graphs: Dict[str, "pynini.FstLike"]):
        """
        Exports graph as OpenFst finite state archive (FAR) file with given file name and rule name.

        Args:
            file_name: exported file name
            graphs: Mapping of a rule name and Pynini WFST graph to be exported
        """
        exporter = export.Exporter(file_name)
        for rule, graph in graphs.items():
            exporter[rule] = graph.optimize()
        exporter.close()
        logger.info(f"Created {file_name}")

    def load_cache(self, far_file: str = None, overwrite_cache: bool = False) -> "pynini.FstLike":
        """
        The grammar stored under name in far_file, or None if there is no far_file, it does not exist, it was built
        from a different config, or overwrite_cache.

        Args:
            far_file: path of the .far cache. None for no cache.
            overwrite_cache: ignore far_file even if it exists
        """
        fst = None
        if not overwrite_cache and far_file and os.path.exists(far_file):
            far = pynini.Far(far_file, mode="r")
            if far.find("__config__") and far.get_fst().string() == self.config:
                fst = far[self.name]
                logger.info(f"{type(self).__name__}.fst was restored from {far_file}.")
            else:
                logger.info(f"{far_file} was built from a different config, rebuilding {type(self).__name__}.")
        return fst

    def write_cache(self, far_file: str = None):
        if far_file:
            os.makedirs(os.path.dirname(os.path.abspath(far_file)), exist_ok=True)
            self.generator_main(
                far_file, {self.name: self.fst, "__config__": pynini.accep(pynini.escape(self.config))}
            )


class TokenFst(GraphFst):
    """
    The grammar of one semiotic class, built by the subclass in its __init__: a tagger, which wraps its output in
    name { } (add_tokens), or a verbalizer, which strips it (delete_tokens). A UnionFst unions it at weight.

    Args:
        name: the class's name, its token name and the rule name in the .far cache
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
        far_file: path of the .far cache. None for no cache.
        overwrite_cache: rebuild and rewrite far_file even if it exists
    """

    def __init__(
        self,
        name: str,
        deterministic: bool = True,
        weight: float = None,
        far_file: str = None,
        overwrite_cache: bool = False,
    ):
        self.deterministic = deterministic
        self.weight = weight
        super().__init__(name, far_file, overwrite_cache)

    def add_tokens(self, fst) -> "pynini.FstLike":
        """
        Wraps class name around to given fst

        Args:
            fst: input fst

        Returns:
            Fst: fst
        """
        return pynutil.insert(f"{self.name} {{ ") + fst + pynutil.insert(" }")

    def delete_tokens(self, fst) -> "pynini.FstLike":
        """
        Deletes class name wrap around output of given fst

        Args:
            fst: input fst

        Returns:
            Fst: fst
        """
        res = (
            pynutil.delete(f"{self.name}")
            + pynini.closure(delete_space)
            + pynutil.delete("{")
            + pynini.closure(delete_space)
            + fst
            + pynini.closure(delete_space)
            + pynutil.delete("}")
        )
        return res @ pynini.cdrewrite(pynini.cross("\u00a0", " "), "", "", NEMO_SIGMA)


class UnionFst(GraphFst):
    """
    A GraphFst built from the entries of fst_dict (a config section's entries). Each entry {graph | rules, weight,
    args} is either a class (graph, a full Python import path) built with args and weight, where a string arg naming
    another entry is that entry's built grammar, or a list of cdrewrite rules (see grammar). The entries, all but those
    in RESERVED, are unioned at their weights into types, which join(types) makes into a sentence; the preprocess
    entry's graph, if present, is applied to the input first and the postprocess entry's to the output last. A
    subclass sets RESERVED and defines join.

    Args:
        name: the rule name in the .far cache
        fst_dict: the entries the grammar is built from, by name
        far_file: path of the .far cache. None for no cache.
        overwrite_cache: rebuild and rewrite far_file even if it exists
        config: what the cache is checked against (see GraphFst); fst_dict if None
    """

    RESERVED = ("preprocess", "postprocess")

    def __init__(
        self, name: str, fst_dict: dict = {}, far_file: str = None, overwrite_cache: bool = False, config=None
    ):
        self.fst_dict = fst_dict
        if config is None:
            config = OmegaConf.to_container(fst_dict, resolve=True) if isinstance(fst_dict, DictConfig) else fst_dict
        super().__init__(name, far_file, overwrite_cache, config)
        if self.fst is None:
            logger.info(f"Creating {type(self).__name__} grammars.")
            self.fst = self.build()

    def grammar(self, name: str, entry: dict = None):
        """
        The grammar of entry <name>, built on first use: its graph class built with its args, or, for an entry with
        rules instead of graph, the (input, output, left, right[, mode]) rules compiled as cdrewrite(cross(input,
        output), left, right, mode=mode) and composed in order, mode "obl" unless given; each element is a string or a
        list of strings (unioned), with "" for no context. Either way the grammar is given the entry's weight, which
        build applies.

        An arg naming another entry gets that entry's grammar, shared. An arg that is itself an entry ({graph | rules,
        weight, args}) gets a new grammar built from it, not shared: entry is that inline entry, built fresh under name.
        """
        shared = entry is None
        if shared:
            if name in self.grammars:
                return self.grammars[name]
            entry = self.fst_dict[name]
        start_time = time.time()
        if entry.get("rules") is not None:
            token = TokenFst(name=name, weight=entry.get("weight", 0.0))
            graph = pynini.cdrewrite("", "", "", NEMO_SIGMA)
            for rule in entry["rules"]:
                tau_in, tau_out, left, right, *mode = [
                    pynini.union(*x) if isinstance(x, (list, ListConfig)) else x for x in rule
                ]
                graph = (
                    graph
                    @ pynini.cdrewrite(
                        pynini.cross(tau_in, tau_out), left, right, NEMO_SIGMA, mode=mode[0] if mode else "obl"
                    )
                ).optimize()
            token.fst = graph
        else:
            package, cls = entry["graph"].rsplit(".", 1)
            cls = getattr(importlib.import_module(package), cls)
            kwargs = {
                arg: (
                    self.grammar(arg, value)
                    if isinstance(value, (dict, DictConfig)) and ("graph" in value or "rules" in value)
                    else self.grammar(value) if isinstance(value, str) and value in self.fst_dict else value
                )
                for arg, value in entry.get("args", {}).items()
            }
            token = cls(**kwargs, weight=entry.get("weight", 0.0))
        if shared:
            self.grammars[name] = token
        logger.debug(f"{name}: {time.time() - start_time: .2f}s -- {token.fst.num_states()} nodes")
        return token

    def build(self) -> "pynini.FstLike":
        """
        Every entry but those in RESERVED, unioned at its weight into types and joined into a sentence by join, between
        the preprocess and postprocess entries' graphs.
        """
        self.grammars = {}
        types = pynini.union(
            *[
                pynutil.add_weight(grammar.fst, grammar.weight)
                for grammar in [self.grammar(name) for name in self.fst_dict if name not in self.RESERVED]
            ]
        ).optimize()
        graph = self.join(types)

        if "preprocess" in self.fst_dict:
            graph = self.grammar("preprocess").fst @ graph
        if "postprocess" in self.fst_dict:
            graph = graph @ self.grammar("postprocess").fst
        return graph.optimize()

    def join(self, types: "pynini.FstLike") -> "pynini.FstLike":
        raise NotImplementedError


class ClassifyFst(UnionFst):
    """
    The tagger of a language, built from fst_dict as a UnionFst. punctuation, if present, is not
    unioned but is the punctuation token of join, at its weight, wrapped in tokens { }; without it there are no
    punctuation tokens. A subclass overrides join for a different sentence join (ko, ru).

    fst_no_digits is the tagger restricted to outputs without digits (normalize_with_audio).

    Args:
        name: the rule name in the .far cache
        fst_dict: the entries the tagger is built from (a language config's graph.taggers)
        far_file: path of the .far cache: restored from if it exists, else written after building. None for no cache.
        overwrite_cache: rebuild and rewrite far_file even if it exists
    """

    RESERVED = UnionFst.RESERVED + ("punctuation",)

    def __init__(
        self,
        name: str = "tokenize_and_classify",
        fst_dict: dict = {},
        far_file: str = None,
        overwrite_cache: bool = False,
    ):
        whitelist = fst_dict.get("whitelist", {}).get("args", {}).get("input_file")
        super().__init__(name, fst_dict, None if whitelist else far_file, overwrite_cache)
        no_digits = pynini.closure(pynini.difference(NEMO_CHAR, NEMO_DIGIT_ARABIC))
        self.fst_no_digits = pynini.compose(self.fst, no_digits).optimize()

    def join(self, types: "pynini.FstLike") -> "pynini.FstLike":
        """
        Punctuation is its own token, attached to a neighbouring token or standing alone; tokens are joined by a run of
        whitespace and punctuation.
        """
        punct = pynini.Fst()
        if "punctuation" in self.fst_dict:
            punctuation = self.grammar("punctuation")
            punct = (
                pynutil.insert("tokens { ")
                + pynutil.add_weight(punctuation.fst, punctuation.weight)
                + pynutil.insert(" }")
            )
        # whitespace inside a punctuation run, so punctuation attached to a token may be spaced ("word .", "( word )")
        punct = pynini.closure(delete_extra_space | (insert_space + punct), 1)
        token = pynutil.insert("tokens { ") + types + pynutil.insert(" }")
        token_plus_punct = pynini.closure(punct + insert_space) + token + pynini.closure(insert_space + punct)

        gap = insert_space + punct + insert_space
        graph = token_plus_punct + pynini.closure(gap + token_plus_punct)
        graph |= punct
        return graph.optimize()


class VerbalizeFst(UnionFst):
    """
    The verbalizer of a language, built from fst_dict as a UnionFst, e.g.
    tokens { name: "its" } tokens { time { hours: "twelve" minutes: "thirty" } } -> its twelve thirty

    types is the verbalizer of a single token. A subclass may override join.

    Args:
        name: the rule name in the .far cache
        fst_dict: the entries the verbalizer is built from (a language config's graph.verbalizers)
        far_file: path of the .far cache: restored from if it exists, else written after building. None for no cache.
        overwrite_cache: rebuild and rewrite far_file even if it exists
    """

    def __init__(
        self,
        name: str = "verbalize",
        fst_dict: dict = {},
        far_file: str = None,
        overwrite_cache: bool = False,
    ):
        super().__init__(name, fst_dict, far_file, overwrite_cache)

    def join(self, types: "pynini.FstLike") -> "pynini.FstLike":
        """Strips each tokens { } and joins the tokens with a single space."""
        graph = (
            pynutil.delete("tokens")
            + pynini.closure(delete_space)
            + pynutil.delete("{")
            + pynini.closure(delete_space)
            + types
            + pynini.closure(delete_space)
            + pynutil.delete("}")
        )
        return (
            pynini.closure(delete_space)
            + pynini.closure(graph + delete_extra_space)
            + graph
            + pynini.closure(delete_space)
        )


class PostProcessFst(UnionFst):
    """
    The post-processor of a language, built from fst_dict as a UnionFst and applied to the whole verbalized sentence.

    types is the union of its entries' grammars, used as is.

    Args:
        name: the rule name in the .far cache
        fst_dict: the entries the post-processor is built from (a language config's final.verbalizers)
        far_file: path of the .far cache: restored from if it exists, else written after building. None for no cache.
        overwrite_cache: rebuild and rewrite far_file even if it exists
    """

    def __init__(
        self,
        name: str = "post_process",
        fst_dict: dict = {},
        far_file: str = None,
        overwrite_cache: bool = False,
    ):
        super().__init__(name, fst_dict, far_file, overwrite_cache)

    def join(self, types: "pynini.FstLike") -> "pynini.FstLike":
        return types


class ClassifyWithAudioFst(UnionFst):
    """
    The audio-based tagger: its output is normalized text, not tokens. Every entry of fst_dict but those in RESERVED
    is composed with the verbalizer of the same name in verbalizers (word's if it has none) and unioned at its weight;
    punctuation is untagged. With lm, every class but word is wrapped in < > for the LM rescorer
    (hybrid/wfst_lm_rescoring.py).

    fst_no_digits is the tagger restricted to outputs without digits.

    Args:
        name: the rule name in the .far cache
        fst_dict: the tagger entries (a language config's graph.taggers)
        verbalizers: the verbalizer entries (a language config's graph.verbalizers)
        lm: wrap every class but word in < >
        far_file: path of the .far cache: restored from if it exists, else written after building. None for no cache.
        overwrite_cache: rebuild and rewrite far_file even if it exists
    """

    RESERVED = ClassifyFst.RESERVED

    def __init__(
        self,
        name: str = "tokenize_with_audio",
        fst_dict: dict = {},
        verbalizers: dict = {},
        lm: bool = False,
        far_file: str = None,
        overwrite_cache: bool = False,
    ):
        self.verbalizers = verbalizers
        self.lm = lm
        config = {
            "taggers": (
                OmegaConf.to_container(fst_dict, resolve=True) if isinstance(fst_dict, DictConfig) else fst_dict
            ),
            "verbalizers": (
                OmegaConf.to_container(verbalizers, resolve=True)
                if isinstance(verbalizers, DictConfig)
                else verbalizers
            ),
            "lm": lm,
        }
        super().__init__(name, fst_dict, far_file, overwrite_cache, config)
        no_digits = pynini.closure(pynini.difference(NEMO_CHAR, NEMO_DIGIT_ARABIC))
        self.fst_no_digits = pynini.compose(self.fst, no_digits).optimize()

    def build(self) -> "pynini.FstLike":
        """
        Every entry but those in RESERVED, composed with its verbalizer, unioned at its weight into types and joined
        into a sentence by join, between the preprocess and postprocess entries' graphs.
        """
        self.grammars = {}
        verbalizers = VerbalizeFst(fst_dict=self.verbalizers).grammars
        classify = {}
        for name in self.fst_dict:
            if name in self.RESERVED:
                continue
            grammar = self.grammar(name)
            verbalizer = verbalizers.get(name, verbalizers["word"])
            classify[name] = pynutil.add_weight(pynini.compose(grammar.fst, verbalizer.fst), grammar.weight)
        if self.lm:
            word = classify.pop("word")
            types = pynutil.insert("< ") + pynini.union(*classify.values()).optimize() + pynutil.insert(" >") | word
        else:
            types = pynini.union(*classify.values()).optimize()
        graph = self.join(types)

        if "preprocess" in self.fst_dict:
            graph = self.grammar("preprocess").fst @ graph
        if "postprocess" in self.fst_dict:
            graph = graph @ self.grammar("postprocess").fst
        return graph.optimize()

    def join(self, types: "pynini.FstLike") -> "pynini.FstLike":
        """
        Punctuation is attached to a neighbouring token or stands alone; tokens are joined by whitespace or by a run of
        whitespace and punctuation. Runs of spaces in the output collapse to one.
        """
        punct = pynini.Fst()
        if "punctuation" in self.fst_dict:
            punctuation = self.grammar("punctuation")
            punct = pynutil.add_weight(punctuation.graph, punctuation.weight)
        punct_run = pynini.closure(delete_extra_space | (insert_space + punct), 1)
        token_plus_punct = pynini.closure(punct_run + insert_space) + types + pynini.closure(insert_space + punct_run)
        graph = token_plus_punct + pynini.closure(
            (delete_extra_space | (insert_space + punct_run + insert_space)) + token_plus_punct
        )
        graph |= punct + pynini.closure(punct_run)
        graph = pynini.closure(delete_space) + graph + pynini.closure(delete_space)

        remove_extra_spaces = pynini.closure(NEMO_NOT_SPACE, 1) + pynini.closure(
            delete_extra_space + pynini.closure(NEMO_NOT_SPACE, 1)
        )
        remove_extra_spaces |= (
            pynini.closure(pynutil.delete(NEMO_SPACE), 1)
            + pynini.closure(NEMO_NOT_SPACE, 1)
            + pynini.closure(delete_extra_space + pynini.closure(NEMO_NOT_SPACE, 1))
        )
        return pynini.compose(graph.optimize(), remove_extra_spaces).optimize()


def delete_field(fst: "pynini.FstLike", field: str) -> "pynini.FstLike":
    """
    fst followed by the deletion of any number of ` <field>: true` and ` field_order: "<x>"` fields, e.g.
    delete_field(graph, "preserve_order")
    """
    return fst + pynini.closure(
        pynutil.delete(f" {field}: true") | (pynutil.delete(" field_order: \"") + NEMO_NOT_QUOTE + delete_double_quote)
    )


def get_abs_path(module: str, rel_path: str) -> str:
    """
    The absolute path of rel_path in the directory of module.

    Args:
        module: full Python import path of a module or package, e.g. nemo_text_processing.text_normalization.lang.en.normalizer
        rel_path: path relative to that module's directory, e.g. data/number/digit.tsv
    """
    return os.path.join(os.path.dirname(importlib.import_module(module).__file__), rel_path)


def load_labels(abs_path):
    """
    loads relative path file as dictionary

    Args:
        abs_path: absolute path

    Returns dictionary of mappings
    """
    with open(abs_path, encoding="utf-8") as label_tsv:
        labels = list(csv.reader(label_tsv, delimiter="\t"))
    return labels


def augment_labels_with_punct_at_end(labels):
    """
    augments labels: if key ends on a punctuation that value does not have, add a new label
    where the value maintains the punctuation

    Args:
        labels : input labels
    Returns:
        additional labels
    """
    res = []
    for label in labels:
        if len(label) > 1:
            if label[0][-1] == "." and label[1][-1] != ".":
                res.append([label[0], label[1] + "."] + label[2:])
    return res


def capitalized_input_graph(
    graph: "pynini.FstLike",
    original_graph_weight: float = None,
    capitalized_graph_weight: float = None,
) -> "pynini.FstLike":
    """
    Allow graph input to be capitalized, e.g. for ITN)

    Args:
        graph: FstGraph
        original_graph_weight: weight to add to the original `graph`
        capitalized_graph_weight: weight to add to the capitalized graph
    """
    capitalized_graph = pynini.compose(TO_LOWER + NEMO_SIGMA, graph).optimize()

    if original_graph_weight is not None:
        graph = pynutil.add_weight(graph, weight=original_graph_weight)

    if capitalized_graph_weight is not None:
        capitalized_graph = pynutil.add_weight(capitalized_graph, weight=capitalized_graph_weight)

    graph |= capitalized_graph
    return graph


def string_map_cased(input_file: str, input_case: str = INPUT_LOWER_CASED):
    labels = load_labels(input_file)

    if input_case == INPUT_CASED:
        additional_labels = []
        for written, spoken, *weight in labels:
            written_capitalized = written[0].upper() + written[1:]
            additional_labels.extend(
                [
                    [
                        written_capitalized,
                        spoken.capitalize(),
                    ],  # first letter capitalized
                    [
                        written_capitalized,
                        spoken.upper().replace(" AND ", " and "),
                    ],  # # add pairs with the all letters capitalized
                ]
            )

            spoken_no_space = spoken.replace(" ", "")
            # add abbreviations without spaces (both lower and upper case), i.e. "BMW" not "B M W"
            if len(spoken) == (2 * len(spoken_no_space) - 1):
                logger.debug(f"This is weight {weight}")
                if len(weight) == 0:
                    additional_labels.extend(
                        [
                            [written, spoken_no_space],
                            [written_capitalized, spoken_no_space.upper()],
                        ]
                    )
                else:
                    additional_labels.extend(
                        [
                            [written, spoken_no_space, weight[0]],
                            [written_capitalized, spoken_no_space.upper(), weight[0]],
                        ]
                    )
        labels += additional_labels

    whitelist = pynini.string_map(labels).invert().optimize()
    return whitelist
