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
import os
import string

import pynini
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
# \x01 opens a span and \x03 closes it; the class's own byte follows the opener, taken from the rest of the band,
# so a span says what it is in two bytes and nothing in the band can appear in text. The band skips \t \n \r, which
# text does carry: a class byte on one of those reads as whitespace and the span is lost
SPAN_OPEN, SPAN_CLOSE = "\x01", "\x03"
# a token group in the tagger's output; it never meets a span, which the tagger reads off its input
TOKEN_OPEN, TOKEN_CLOSE = "\x01", "\x02"
SPAN_CLASS_BYTES = tuple(c for c in range(4, 32) if chr(c) not in "\t\n\r")
SPAN_MARKS = pynini.union(*(chr(c) for c in range(1, 32) if chr(c) not in "\t\n\r"))
NEMO_UNMARKED = pynini.closure(pynini.difference(NEMO_CHAR, SPAN_MARKS))
# unmarked text never competes with a class reading -- a routed class needs its marks and a bare word cannot hold
# one -- so the passthrough costs nothing; at 100 a word, a line's cost reached the thousands, where float32 cannot
# resolve the grammars' 1e-4 preferences ("one hundred and eighteen" lost to "one hundred eighteen")
UNMARKED_WEIGHT = 0.0

MIN_NEG_WEIGHT = -0.0001
MIN_POS_WEIGHT = 0.0001
MAX_NEG_WEIGHT = -1000.0
MAX_POS_WEIGHT = 1000.0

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


class GraphFst:
    """
    A grammar built by the subclass in its __init__, or restored from a .far cache without running __init__ (the
    load_cache classmethod). The cache itself -- reading and writing the .far, and the config each grammar is checked
    against -- belongs to the owner (utils/normalize_utils.py).

    Args:
        name: the grammar's name, under which it is stored in the .far cache
    """

    def __init__(self, name: str):
        self.name = name
        self.fst = None

    def __call__(self, text: "pynini.FstLike", nshortest: int = 1) -> "pynini.Fst":
        """
        The output lattice of text through fst: its nshortest paths, projected to the output side. Empty if fst
        rejects text. text is a string, escaped here, or a lattice another grammar produced: a folded grammar outputs
        merged labels, which are not a string until the owner's decoder -- itself a GraphFst -- has mapped them back.
        """
        lattice = pynini.escape(text) if isinstance(text, str) else text
        lattice = pynini.shortestpath(lattice @ self.fst, nshortest=nshortest, unique=True)
        return lattice.project("output").rmepsilon()

    @property
    def fst(self) -> "pynini.FstLike":
        return self._fst

    @fst.setter
    def fst(self, fst):
        self._fst = fst

    @classmethod
    def load_cache(cls, name: str, fst: "pynini.FstLike", **attrs) -> "GraphFst":
        """
        An instance of cls holding fst under name, made without running __init__, with attrs set on it. The caller
        has read fst from the .far cache and checked its config there (utils/normalize_utils.restore).

        Args:
            name: the grammar's name in the .far cache
            fst: the grammar read from the cache
        """
        self = cls.__new__(cls)
        self.name, self.fst = name, fst
        [setattr(self, k, v) for k, v in attrs.items()]
        return self


class TokenFst(GraphFst):
    """
    The grammar of one semiotic class, built by the subclass in its __init__: a tagger, which wraps its output in
    name { } (add_tokens), or a verbalizer, which strips it (delete_tokens). A UnionFst unions it at weight.

    A subclass declares the shape of its tag with two class attributes, which a config entry may override:

        fields: every field the tag may carry, e.g. {"hours", "minutes", "seconds", "suffix", "zone"}. Required:
            a class that declares none cannot be instantiated.
        layout: the field sequences the grammar accepts, each a list of field names in order, e.g.
            [["hours"], ["hours", "minutes"], ["hours", "minutes", "seconds"]]; a name may carry a ``name:class``
            annotation naming the semiotic class its value comes from. It limits the field orders the permutation
            generator tries for the class, and a tagger layout equal to its verbalizer's marks the class fusable --
            so the sequences are kept sorted, or two grammars accepting the same orders will not compare equal.
            None, the default, means the grammar accepts every order, and the generator permutes lazily over the
            fields a token carries rather than walking a trie.

    Args:
        name: the class's name, its token name and the rule name in the .far cache
        deterministic: if True will provide a single transduction option,
            for False multiple transduction are generated (used for audio-based normalization)
        weight: the grammar's weight in a UnionFst's union
        fields: overrides the class attribute of the same name
        layout: overrides the class attribute of the same name
    """

    layout = None

    def __init__(
        self,
        name: str,
        deterministic: bool = True,
        weight: float = None,
        fields: set = None,
        layout: list = None,
    ):
        self.deterministic = deterministic
        self.weight = weight
        if fields is not None:
            self.fields = set(fields)
        if layout is not None:
            self.layout = [list(sequence) for sequence in layout]
        if self.fields is None:
            raise ValueError(f"{type(self).__name__} declares no fields: every semiotic class must declare its own.")
        super().__init__(name)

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


    def add_router(self, byte: int):
        """
        Makes this class read the span the spanner marked for it: the opener and its byte come off the input and the
        class tags what is inside as it always did. The marks are required, not optional -- reading bare text would
        let the class take a span another class opened, and the text between spans is not its to read.

        Args:
            byte: the class's own byte, SPAN_CLASS_BYTES at its position in the tagger's grammars
        """
        strip = pynutil.delete(SPAN_OPEN + chr(byte)) + NEMO_UNMARKED + pynutil.delete(SPAN_CLOSE)
        self.fst = (strip @ self.fst).optimize()


class UnionFst(GraphFst):
    """
    A GraphFst built from fst_dict, the built grammars of a config section by name (utils/normalize_utils.
    build_grammars). All but those in RESERVED are unioned at their weights into types, which join(types) makes into a
    sentence; the preprocess grammar, if present, is applied to the input first and the postprocess grammar to the
    output last. A subclass sets RESERVED and defines join.

    Args:
        name: the rule name in the .far cache
        fst_dict: the grammars the union is built from, by name
    """

    RESERVED = ("preprocess", "postprocess")

    def __init__(self, name: str, fst_dict: dict = {}):
        self.fst_dict = fst_dict
        super().__init__(name)
        logger.info(f"Creating {type(self).__name__} grammars.")
        self.fst = self.build()

    @classmethod
    def load_cache(cls, name: str, fst: "pynini.FstLike", **attrs) -> "UnionFst":
        """The restored grammar (see GraphFst.load_cache), with an empty fst_dict: build never runs on it."""
        return super().load_cache(name, fst, fst_dict={}, **attrs)

    def build(self) -> "pynini.FstLike":
        """
        Every grammar but those in RESERVED, unioned at its weight into types and joined into a sentence by join,
        between the preprocess and postprocess grammars.
        """
        types = pynini.union(
            *[
                pynutil.add_weight(grammar.fst, grammar.weight)
                for name, grammar in self.fst_dict.items()
                if name not in self.RESERVED
            ]
        ).optimize()
        graph = self.join(types)

        if "preprocess" in self.fst_dict:
            graph = self.fst_dict["preprocess"].fst @ graph
        if "postprocess" in self.fst_dict:
            graph = graph @ self.fst_dict["postprocess"].fst
        return graph.optimize()

    def join(self, types: "pynini.FstLike") -> "pynini.FstLike":
        raise NotImplementedError


class ClassifyFst(UnionFst):
    """
    The tagger of a language, built from fst_dict as a UnionFst. punctuation, if present, is not
    unioned but is the punctuation token of join, at its weight, between TOKEN_OPEN and TOKEN_CLOSE; without it there
    are no punctuation tokens. A subclass overrides join for a different sentence join (ko, ru).

    fst_no_digits is the tagger restricted to outputs without digits (normalize_with_audio).

    With a verbalizer, a class whose tagger layout is contained in its verbalizer's (fused) is composed with that
    verbalizer and emits its spoken form as plain text, outside any token group. Any other class stays a group for the
    permutation path.

    Args:
        name: the rule name in the .far cache
        fst_dict: the grammars the tagger is built from (a language config's graph.taggers, built)
        verbalizer: the VerbalizeFst to fuse classes with; None for no fusion
        router: the classes read spans a spanner marked (TokenFst.add_router), so the text between those spans is
            passed through as it stands rather than tagged, which is why a routed tagger builds no word grammar
    """

    RESERVED = UnionFst.RESERVED + ("punctuation",)
    verbalizer = None
    router = False

    def __init__(
        self,
        name: str = "tokenize_and_classify",
        fst_dict: dict = {},
        verbalizer: "VerbalizeFst" = None,
        router: bool = False,
    ):
        self.verbalizer, self.router = verbalizer, router
        super().__init__(name, fst_dict)
        no_digits = pynini.closure(pynini.difference(NEMO_CHAR, NEMO_DIGIT_ARABIC))
        self.fst_no_digits = pynini.compose(self.fst, no_digits).optimize()

    @classmethod
    def load_cache(cls, name: str, fst: "pynini.FstLike", **attrs) -> "ClassifyFst":
        """The restored tagger (see GraphFst.load_cache), with fst_no_digits taken off the restored fst."""
        self = super().load_cache(name, fst, **attrs)
        no_digits = pynini.closure(pynini.difference(NEMO_CHAR, NEMO_DIGIT_ARABIC))
        self.fst_no_digits = pynini.compose(self.fst, no_digits).optimize()
        return self

    def build(self) -> "pynini.FstLike":
        if self.verbalizer is None:
            return super().build()
        layout = lambda grammar: getattr(grammar, "layout", None)
        fused_names = {
            name
            for name, grammar in self.fst_dict.items()
            if name not in self.RESERVED
            and name in self.verbalizer.fst_dict
            # every order the tagger emits must be one the verbalizer reads, or composing would drop that reading;
            # a verbalizer with no layout reads every order
            and (
                layout(self.verbalizer.fst_dict[name]) is None
                or layout(grammar) is not None
                and {tuple(o) for o in layout(grammar)} <= {tuple(o) for o in layout(self.verbalizer.fst_dict[name])}
            )
        }
        types, fused = [], []
        for name, grammar in self.fst_dict.items():
            if name in self.RESERVED:
                continue
            fst = grammar.fst
            if name in fused_names:
                composed = fst @ self.verbalizer.fst_dict[name].fst
                # a tagger can emit what its own verbalizer cannot read alone (hi measure splits "200x10" into a measure
                # group and a cardinal one), and composing drops those inputs; such a class is left unfused
                tagged = pynini.arcmap(fst.copy().project("input"), map_type="rmweight").rmepsilon()
                kept = pynini.arcmap(composed.copy().project("input"), map_type="rmweight").rmepsilon()
                if pynini.difference(tagged, pynini.determinize(kept)).connect().num_states() == 0:
                    fst = composed
                else:
                    fused_names.discard(name)
            fst = fst.optimize()
            (fused if name in fused_names else types).append(pynutil.add_weight(fst, grammar.weight))
        # every class may be fused (fr, once routing drops word), leaving no token groups at all
        graph = self.join(
            pynini.union(*types).optimize() if types else None, pynini.union(*fused).optimize() if fused else None
        )
        if "preprocess" in self.fst_dict:
            graph = self.fst_dict["preprocess"].fst @ graph
        if "postprocess" in self.fst_dict:
            graph = graph @ self.fst_dict["postprocess"].fst
        return graph.optimize()

    def join(self, types: "pynini.FstLike", fused: "pynini.FstLike" = None) -> "pynini.FstLike":
        """
        Punctuation is its own token, attached to a neighbouring token or standing alone; tokens are joined by a run of
        whitespace and punctuation. fused, the fused classes' plain-text output, stands as a token without the group marks.
        """
        punct = pynini.Fst()
        if "punctuation" in self.fst_dict:
            punctuation = self.fst_dict["punctuation"]
            punct = (
                pynutil.insert(TOKEN_OPEN + " ")
                + pynutil.add_weight(punctuation.fst, punctuation.weight)
                + pynutil.insert(" " + TOKEN_CLOSE)
            )
        # whitespace inside a punctuation run, so punctuation attached to a token may be spaced ("word .", "( word )")
        punct = pynini.closure(delete_extra_space | (insert_space + punct), 1)
        token = pynutil.insert(TOKEN_OPEN + " ") + types + pynutil.insert(" " + TOKEN_CLOSE) if types else pynini.Fst()
        if fused is not None:
            token = token | fused
        if self.router:
            unmarked = pynini.closure(pynini.difference(NEMO_NOT_SPACE, SPAN_MARKS), 1)
            token = token | pynutil.add_weight(unmarked, UNMARKED_WEIGHT)
        token_plus_punct = pynini.closure(punct + insert_space) + token + pynini.closure(insert_space + punct)

        gap = insert_space + punct + insert_space
        graph = token_plus_punct + pynini.closure(gap + token_plus_punct)
        graph |= punct
        return graph.optimize()


class SpannerFst(UnionFst):
    """
    The span acceptor of a tagger: every class (punctuation included) as its input acceptor between \x01 and its own
    byte, and \x03, at the class's weight, joined into a sentence as ClassifyFst.join joins but without the group marks
    and without its delete_extra_space / insert_space, which only rewrite the tagger's output -- the input's
    whitespace is copied, so a span's marks sit where the span does. Its best path is the input with each token's
    span marked by its class, except word, which is left unmarked as it needs no second pass. Built from the tagger's
    own grammars, so it compiles no class of its own, and kept in the tagger's .far cache under name.

    Args:
        name: the rule name in the .far cache
        fst_dict: the grammars the tagger is built from (a language config's graph.taggers, built)
    """

    def __init__(self, name: str = "spanner", fst_dict: dict = {}):
        super().__init__(name, fst_dict)

    def build(self) -> "pynini.FstLike":
        """
        Every class but those in RESERVED, its input acceptor marked with its name at its weight: punctuation joins
        the whitespace between tokens as the separator punct, the rest are unioned into types. Unlike the tagger,
        punctuation is not RESERVED here -- the spanner marks it like any other class.

        Two spans may not abut: a punct run between them is what keeps a word from being read as two spans of its
        own ("paid" as whitelist "pa" + whitelist "id").
        """
        types, punct = [], pynini.closure(NEMO_WHITE_SPACE, 1)
        order = {n: i for i, n in enumerate(self.fst_dict)}
        for name, grammar in self.fst_dict.items():
            if name in self.RESERVED:
                continue
            fst = grammar.fst.copy().project("input")
            if name != "word":
                fst = pynutil.insert(SPAN_OPEN + chr(SPAN_CLASS_BYTES[order[name]])) + fst + pynutil.insert(SPAN_CLOSE)
            fst = pynutil.add_weight(fst, grammar.weight)
            if name == "punctuation":
                punct = punct | fst
            else:
                types.append(fst)
        types, punct = pynini.union(*types).optimize(), pynini.closure(punct, 1)
        token_plus_punct = pynini.closure(punct) + types + pynini.closure(punct)
        graph = (token_plus_punct + pynini.closure(punct + token_plus_punct)) | punct
        if "preprocess" in self.fst_dict:
            graph = self.fst_dict["preprocess"].fst @ graph
        return graph.optimize()


class VerbalizeFst(UnionFst):
    """
    The verbalizer of a language, built from fst_dict as a UnionFst, e.g.
    its \x01 time { hours: "twelve" minutes: "thirty" } \x02 -> its twelve thirty

    types is the verbalizer of a single token. A subclass may override join.

    Args:
        name: the rule name in the .far cache
        fst_dict: the grammars the verbalizer is built from (a language config's graph.verbalizers, built)
    """

    def __init__(
        self,
        name: str = "verbalize",
        fst_dict: dict = {},
    ):
        super().__init__(name, fst_dict)

    def join(self, types: "pynini.FstLike") -> "pynini.FstLike":
        """Strips each token group's marks and joins the groups with a single space; a bare word passes as it is."""
        graph = (
            pynutil.delete(TOKEN_OPEN)
            + pynini.closure(delete_space)
            + types
            + pynini.closure(delete_space)
            + pynutil.delete(TOKEN_CLOSE)
        )
        # a bare word a routed tagger passed through; it can hold no mark, so a permutation the verbalizer rejects can
        # never be read as a run of bare words instead
        word = pynini.closure(pynini.difference(NEMO_NOT_SPACE, SPAN_MARKS), 1)
        graph |= pynutil.add_weight(word, UNMARKED_WEIGHT)
        return (
            pynini.closure(delete_space)
            + pynini.closure(graph + delete_extra_space)
            + graph
            + pynini.closure(delete_space)
        )


class PostProcessFst(UnionFst):
    """
    The post-processor of a language, built from fst_dict as a UnionFst and applied to the whole verbalized sentence,
    then every run of spaces made one space. With an empty fst_dict it only collapses spaces.

    types is the union of its entries' grammars, used as is.

    Args:
        name: the rule name in the .far cache
        fst_dict: the grammars the post-processor is built from (a language config's final.verbalizers, built)
    """

    def __init__(
        self,
        name: str = "post_process",
        fst_dict: dict = {},
    ):
        super().__init__(name, fst_dict)

    def build(self) -> "pynini.FstLike":
        graph = super().build() if self.fst_dict else NEMO_SIGMA
        # the whole run, between non-spaces or the string's ends, so a run has a single rewrite
        edge = lambda end: pynini.union(end, NEMO_NOT_SPACE)
        spaces = pynini.cdrewrite(
            pynini.cross(pynini.closure(NEMO_SPACE, 2), NEMO_SPACE), edge("[BOS]"), edge("[EOS]"), NEMO_SIGMA
        )
        return (graph @ spaces).optimize()

    def __call__(self, text: str, nshortest: int = 1) -> "pynini.Fst":
        """
        As GraphFst.__call__, but the lattice is projected to the output side before the shortest path: a shortest
        path over the transducer breaks the grammars' quote-space ties the other way.
        """
        lattice = (pynini.escape(text) @ self.fst).project("output").rmepsilon()
        lattice = pynini.shortestpath(lattice, nshortest=nshortest, unique=True)
        return lattice.project("output").rmepsilon()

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
        fst_dict: the tagger grammars (a language config's graph.taggers, built)
        verbalizers: the verbalizer grammars (a language config's graph.verbalizers, built)
        lm: wrap every class but word in < >
    """

    RESERVED = ClassifyFst.RESERVED

    def __init__(
        self,
        name: str = "tokenize_with_audio",
        fst_dict: dict = {},
        verbalizers: dict = {},
        lm: bool = False,
    ):
        self.verbalizers = verbalizers
        self.lm = lm
        super().__init__(name, fst_dict)
        no_digits = pynini.closure(pynini.difference(NEMO_CHAR, NEMO_DIGIT_ARABIC))
        self.fst_no_digits = pynini.compose(self.fst, no_digits).optimize()

    def build(self) -> "pynini.FstLike":
        """
        Every grammar but those in RESERVED, composed with its verbalizer, unioned at its weight into types and
        joined into a sentence by join, between the preprocess and postprocess grammars.
        """
        classify = {}
        for name, grammar in self.fst_dict.items():
            if name in self.RESERVED:
                continue
            verbalizer = self.verbalizers.get(name, self.verbalizers["word"])
            classify[name] = pynutil.add_weight(pynini.compose(grammar.fst, verbalizer.fst), grammar.weight)
        if self.lm:
            word = classify.pop("word")
            types = pynutil.insert("< ") + pynini.union(*classify.values()).optimize() + pynutil.insert(" >") | word
        else:
            types = pynini.union(*classify.values()).optimize()
        graph = self.join(types)

        if "preprocess" in self.fst_dict:
            graph = self.fst_dict["preprocess"].fst @ graph
        if "postprocess" in self.fst_dict:
            graph = graph @ self.fst_dict["postprocess"].fst
        return graph.optimize()

    def join(self, types: "pynini.FstLike") -> "pynini.FstLike":
        """
        Punctuation is attached to a neighbouring token or stands alone; tokens are joined by whitespace or by a run of
        whitespace and punctuation. Runs of spaces in the output collapse to one.
        """
        punct = pynini.Fst()
        if "punctuation" in self.fst_dict:
            punctuation = self.fst_dict["punctuation"]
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
