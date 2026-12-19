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

import itertools
import re
import string
from collections import OrderedDict
from math import factorial, prod
from typing import Callable, Dict, Iterator, List, Optional, Union

import pynini
from pynini.lib import pynutil, utf8

from nemo_text_processing.text_normalization.base.graph_utils import TOKEN_CLOSE, TOKEN_OPEN
from nemo_text_processing.text_normalization.utils.normalize_utils import PRESERVE_ORDER_KEY

try:
    from nemo_text_processing.text_normalization.utils.fastperm import generate_permutations as c_generate_permutations
except ImportError:
    c_generate_permutations = None


def build_trie(layout: list) -> dict:
    """
    Builds the trie of the field orders a layout allows.

    Args:
        layout: the allowed field orders, each a list of field names, e.g. [["integer"], ["negative", "integer"]];
            a name may carry a ``name:class`` annotation naming the semiotic class its value comes from

    Returns:
        nested dict, field name -> subtrie; the key None marks the end of an allowed order
    """
    trie = {}
    for order in layout:
        node = trie
        for field in order:
            node = node.setdefault(field.split(":")[0], {})
        node[None] = True
    return trie


def covers(outer: dict, inner: dict) -> bool:
    """
    Whether every field order of trie inner is also an order of trie outer (both from ``build_trie``)
    """
    return all((None in outer) if k is None else (k in outer and covers(outer[k], v)) for k, v in inner.items())


def trie_orders(trie: dict, prefix: tuple = ()) -> Iterator[tuple]:
    """
    Yields every field order of a trie from ``build_trie``
    """
    for k, v in trie.items():
        if k is None:
            yield prefix
        else:
            yield from trie_orders(v, prefix + (k,))


_WS = pynini.closure(" ")
_QUOTED = '"' + pynini.closure(pynini.difference(utf8.VALID_UTF8_CHAR, '"')) + '"'
_NOT_BRACE = pynini.difference(utf8.VALID_UTF8_CHAR, pynini.union('"', "{", "}"))
# a field's value in a serialized token: quoted, true, or a block nested one level deep
_VALUE = (_WS + ":" + _WS + (_QUOTED | "true")) | (_WS + "{" + pynini.closure(_NOT_BRACE | _QUOTED) + "}")


def order_filter(name: str, orders: List[tuple]) -> "pynini.Fst":
    """
    Acceptor of serialized ``name { ... }`` tokens whose top-level fields come in one of orders
    """
    branches = []
    for order in orders:
        g = pynini.accep(name) + _WS + "{"
        for field in order:
            g += _WS + field + _VALUE
        branches.append(g + _WS + "}")
    return pynini.union(*branches).optimize()


def field_units(tagger: "pynini.Fst", name: str, order: tuple, field: str, cap: int = 20000) -> Optional[List[str]]:
    """
    The serialized ``field: value`` units field takes in the tagger's name tokens with fields in order, or None if they
    are unbounded or more than cap
    """
    extract = pynutil.delete(pynini.accep(name) + _WS + "{")
    for f in order:
        extract += (pynutil.delete(_WS) + f + _VALUE) if f == field else pynutil.delete(_WS + f + _VALUE)
    units = (tagger.copy().project("output") @ (extract + pynutil.delete(_WS + "}"))).project("output").optimize()
    if units.num_states() == 0 or units.properties(pynini.CYCLIC, True) == pynini.CYCLIC:
        return None
    out = []
    for u in units.paths().ostrings():
        out.append(u)
        if len(out) > cap:
            return None
    return out


def reorder(
    name: str, source: tuple, target: tuple, units: Callable[[str], Optional[List[str]]]
) -> Optional["pynini.Fst"]:
    """
    Transducer moving serialized ``name { ... }`` tokens from field order source to target, or None if a field that has
    to be held takes unbounded values. Fields that arrive before their place are held and re-emitted, which a
    finite-state reorder can only do one value at a time, so a held field's every value is a branch (units(field), e.g.
    from ``field_units``).
    """
    plan, buffered, i = [], [], 0
    for f in source:
        if f == target[i]:
            plan.append(("keep", f))
            i += 1
            while i < len(target) and target[i] in buffered:
                plan.append(("emit", target[i]))
                buffered.remove(target[i])
                i += 1
        else:
            plan.append(("hold", f))
            buffered.append(f)
    held = [f for act, f in plan if act == "hold"]
    values = [units(f) for f in held]
    if any(v is None for v in values):
        return None
    branches = []
    for combo in itertools.product(*values):
        unit = dict(zip(held, combo))
        g = pynini.accep(name) + _WS + "{"
        for act, f in plan:
            if act == "keep":
                g += pynutil.delete(_WS) + pynutil.insert(" ") + f + _VALUE
            elif act == "hold":
                g += pynutil.delete(_WS + unit[f])
            else:
                g += pynutil.insert(" " + unit[f])
        branches.append(g + _WS + "}")
    return pynini.union(*branches).optimize()


EOS = "<EOS>"


class TokenParser:
    """
    Parses tokenized/classified text, e.g. '\x01 money { integer: "20" currency: "$" } \x02 left'

    Args
        text: tokenized text
    """

    def __call__(self, text):
        """
        Setup function

        Args:
            text: text to be parsed

        """
        self.text = text
        self.len_text = len(text)
        self.char = text[0]  # cannot handle empty string
        self.index = 0
        return self

    def parse(self, top: bool = True) -> List[Union[dict, str]]:
        """
        Main function. Implements grammar:
        A -> space F space F space F ... space

        At the top level a token group is TOKEN_OPEN A TOKEN_CLOSE, kept as {"tokens": A}, and a word outside any
        group (a routed tagger passes the text between spans through untagged) is kept as a plain string in its
        place, so only the groups are permuted.

        Returns list of dictionaries and strings
        """
        l = list()
        while self.parse_ws():
            if top and self.char == TOKEN_OPEN:
                self.parse_char(TOKEN_OPEN)
                l.append(OrderedDict(tokens=self.parse_group()))
                self.parse_char(TOKEN_CLOSE)
                continue
            if top:
                l.append(self.parse_literal())
                continue
            token = self.parse_token()
            if not token:
                break
            l.append(token)
        return l

    def parse_group(self) -> OrderedDict:
        """A token group's fields, up to its TOKEN_CLOSE, flattened into one dictionary."""
        d = OrderedDict()
        for tok_dict in self.parse(top=False):
            d.update(tok_dict)
        return d

    def parse_literal(self) -> str:
        """Reads up to the next space or the end."""
        l = []
        while self.char not in (EOS, " ", TOKEN_OPEN):
            l.append(self.char)
            self.read()
        return "".join(l)

    def parse_token(self) -> Dict[str, Union[str, dict]]:
        """
        Implements grammar:
        F-> no_space KG no_space

        Returns: K, G as dictionary values
        """
        d = OrderedDict()
        key = self.parse_string_key()
        if key is None:
            return None
        self.parse_ws()
        if key == PRESERVE_ORDER_KEY:
            self.parse_char(":")
            self.parse_ws()
            value = self.parse_chars("true")
        else:
            value = self.parse_token_value()

        d[key] = value
        return d

    def parse_token_value(self) -> Union[str, dict]:
        """
        Implements grammar:
        G-> no_space :"VALUE" no_space | no_space {A} no_space

        Returns: string or dictionary
        """
        if self.char == ":":
            self.parse_char(":")
            self.parse_ws()
            self.parse_char("\"")
            value_string = self.parse_string_value()
            self.parse_char("\"")
            return value_string
        elif self.char == "{":
            d = OrderedDict()
            self.parse_char("{")
            list_token_dicts = self.parse(top=False)
            # flatten tokens
            for tok_dict in list_token_dicts:
                for k, v in tok_dict.items():
                    d[k] = v
            self.parse_char("}")
            return d
        else:
            raise ValueError()

    def parse_char(self, exp) -> bool:
        """
        Parses character

        Args:
            exp: character to read in

        Returns true if successful
        """
        assert self.char == exp
        self.read()
        return True

    def parse_chars(self, exp) -> bool:
        """
        Parses characters

        Args:
            exp: characters to read in

        Returns true if successful
        """
        ok = False
        for x in exp:
            ok |= self.parse_char(x)
        return ok

    def parse_string_key(self) -> str:
        """
        Parses string key, can only contain ascii and '_' characters

        Returns parsed string key
        """
        assert self.char not in string.whitespace and self.char != EOS
        incl_criterium = string.ascii_letters + "_"
        l = []
        while self.char in incl_criterium:
            l.append(self.char)
            if not self.read():
                raise ValueError()

        if not l:
            return None
        return "".join(l)

    def parse_string_value(self) -> str:
        """
        Parses string value, ends with quote followed by space

        Returns parsed string value
        """
        # assert self.char not in string.whitespace and self.char != EOS
        assert self.char != EOS
        l = []
        while self.char != "\"" or self.text[self.index + 1] != " ":
            l.append(self.char)
            if not self.read():
                raise ValueError()

        if not l:
            return None
        return "".join(l)

    def parse_ws(self):
        """
        Deletes whitespaces.

        Returns true if not EOS after parsing
        """
        not_eos = self.char != EOS
        while not_eos and self.char == " ":
            not_eos = self.read()
        return not_eos

    def read(self):
        """
        Reads in next char.

        Returns true if not EOS
        """
        if self.index < self.len_text - 1:  # should be unique
            self.index += 1
            self.char = self.text[self.index]
            return True
        self.char = EOS
        return False


class PermutationGenerator:
    """
    Parses a tagger's output into tokens (``TokenParser``), splits them so that no split has more than
    max_number_of_permutations_per_split permutations, and yields each split's permutations (``generate_permutations``)
    in turn.

    Args:
        tries: class name -> trie from ``build_trie``; a class with a trie gets only the orders its layout allows
        max_number_of_permutations_per_split: the most permutations a split may generate
    """

    def __init__(self, tries: Dict[str, dict] = None, max_number_of_permutations_per_split: int = 729):
        self.tries = tries or {}
        self.max_number_of_permutations_per_split = max_number_of_permutations_per_split
        self.parser = TokenParser()

    def __call__(self, tagged_text: str) -> Iterator[Iterator[str]]:
        tokens = self.parser(tagged_text).parse()
        for split in self.split_tokens_to_reduce_number_of_permutations(tokens):
            yield (
                c_generate_permutations(split, self.tries)
                if c_generate_permutations
                else self.generate_permutations(split)
            )

    def generate_permutations(self, tokens: List[dict]) -> Iterator[str]:
        """
        Yields string serializations of a list of dictionaries in every permutation of their fields, lazily; a bare
        word (a string) is its own only permutation

        Args:
            tokens: list of dictionaries and strings
        """

        def product(i):
            if i == len(tokens):
                yield ""
                return
            for p in [f" {tokens[i]} "] if isinstance(tokens[i], str) else self.permute(tokens[i]):
                for rest in product(i + 1):
                    yield p + rest

        return product(0)

    def permute(self, d: OrderedDict, name: str = None) -> Iterator[str]:
        """
        Yields string serializations of the reorderings of a (nested) dictionary, lazily; a class with a trie gets only
        the orders its layout allows

        Args:
            d: (nested) dictionary of key value pairs
            name: the key d is the value of
        """
        if PRESERVE_ORDER_KEY in d:
            orders = (tuple(d.items()),)
        else:
            orders = self.field_orders(list(d.items()), self.tries.get(name))
        for perm in orders:
            yield from self._serialize(perm, 0)

    def _serialize(self, perm: tuple, i: int) -> Iterator[str]:
        if i == len(perm):
            yield ""
            return
        k, v = perm[i]
        if isinstance(v, str):
            heads = (f"{k}: \"{v}\" ",)
        elif isinstance(v, OrderedDict):
            heads = (
                (f"{TOKEN_OPEN} " + r + f" {TOKEN_CLOSE} " if k == "tokens" else f" {k} {{ " + r + " } ")
                for r in self.permute(v, k)
            )
        elif isinstance(v, bool):
            heads = (f"{k}: true ",)
        else:
            raise ValueError("Key: " + str(k) + " Value: " + str(v))
        for head in heads:
            for rest in self._serialize(perm, i + 1):
                yield head + rest

    @staticmethod
    def field_orders(items: list, trie: Optional[dict]) -> Iterator[tuple]:
        """
        Yields the orders of items lazily, in ``itertools.permutations`` order: every order if trie is None, else only
        the orders trie allows, never growing an order past a prefix trie rejects.

        Args:
            items: (key, value) pairs in the order they arrived
            trie: from ``build_trie``, or None for no restriction
        """
        if not items:
            if trie is None or None in trie:
                yield ()
            return
        for i, (k, v) in enumerate(items):
            if trie is not None and k not in trie:
                continue
            for rest in PermutationGenerator.field_orders(
                items[:i] + items[i + 1 :], None if trie is None else trie[k]
            ):
                yield ((k, v),) + rest

    @staticmethod
    def estimate_number_of_permutations_in_nested_dict(token_group: Dict[str, Union[OrderedDict, str, bool]]) -> int:
        return factorial(len(token_group)) * prod(
            PermutationGenerator.estimate_number_of_permutations_in_nested_dict(v)
            for v in token_group.values()
            if isinstance(v, dict)
        )

    def split_tokens_to_reduce_number_of_permutations(self, tokens: List[dict]) -> List[List[dict]]:
        """
        Splits a sequence of tokens in a smaller sequences of tokens in a way that maximum number of composite
        tokens permutations does not exceed ``max_number_of_permutations_per_split``.

        For example,

        .. code-block:: python

             tokens = [
                {"tokens": {"date": {"year": "twenty eighteen", "month": "december", "day": "thirty one"}}},
                {"tokens": {"date": {"year": "twenty eighteen", "month": "january", "day": "eight"}}},
            ]
            split = PermutationGenerator(max_number_of_permutations_per_split=6).split_tokens_to_reduce_number_of_permutations(tokens)
            assert split == [
                [{"tokens": {"date": {"year": "twenty eighteen", "month": "december", "day": "thirty one"}}}],
                [{"tokens": {"date": {"year": "twenty eighteen", "month": "january", "day": "eight"}}}],
            ]

        Date tokens contain 3 items each which gives 6 permutations for every date. Since there are 2 dates, total
        number of permutations would be ``6 * 6 == 36``. ``max_number_of_permutations_per_split`` equals 6,
        so input sequence of tokens is split into 2 smaller sequences.

        Args:
            tokens: a list of dictionaries, possibly nested, and strings

        Returns:
            a list of smaller sequences of tokens resulting from ``tokens`` split.
        """
        cap = self.max_number_of_permutations_per_split
        splits = []
        prev_end_of_split = 0
        current_number_of_permutations = 1
        for i, token_group in enumerate(tokens):
            n = 1 if isinstance(token_group, str) else self.estimate_number_of_permutations_in_nested_dict(token_group)
            if n * current_number_of_permutations > cap:
                splits.append(tokens[prev_end_of_split:i])
                prev_end_of_split = i
                current_number_of_permutations = 1
            if n > cap:
                raise ValueError(
                    f"Could not split token list with respect to condition that every split can generate number of "
                    f"permutations less or equal to "
                    f"`max_number_of_permutations_per_split={cap}`. "
                    f"There is an unsplittable token group that generates more than "
                    f"{cap} permutations. Try to increase "
                    f"`--max_number_of_permutations_per_split` parameter."
                )
            current_number_of_permutations *= n
        splits.append(tokens[prev_end_of_split:])
        return splits
