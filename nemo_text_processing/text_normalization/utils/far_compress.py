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

import heapq
import multiprocessing
import os
from typing import NamedTuple

import pynini

try:
    from nemo_text_processing.text_normalization.utils.fastarc import add_arcs, fill
    from nemo_text_processing.text_normalization.utils.fastarc import fold as c_fold

    CYTHON = True
except ImportError:
    CYTHON = False

# Merged output labels start above every byte and Unicode code point; tok maps each merged byte string to its label.
BASE = 1 << 20


class Node(NamedTuple):
    """
    One prefix on prune's frontier. weight leads, so a heap of these pops the cheapest first; inputs and outputs are
    interned prefix ids, and first is the index of the arc the path left the state under analysis by.
    """

    weight: float
    state: int
    depth: int
    inputs: int
    outputs: int
    first: int


_analyse = None


def _worker(q):
    """prune's per-state analysis in a forked pool; the closure comes with the fork, so only q is sent."""
    return q, _analyse(q)


def prune(f, n, k=1, cap=20000, eps=1e-3, jobs=1):
    """
    f without the arcs that cannot begin a k-best path, found by looking n arcs ahead.

    From every state with more than one arc, enumerate the paths of up to n arcs and group their prefixes by the
    input labels read and the state reached. Prefixes of one group continue identically, so one is dominated when a
    strictly cheaper prefix of its group carries the same output, or when k strictly cheaper ones carry distinct
    outputs. An arc goes only when every path through it meets a dominated prefix within n arcs: a path still
    undominated after n, or at a final state, keeps it. A state whose enumeration passes cap nodes is left alone:
    on the en tagger that bound costs nothing (capped and uncapped keep the identical arcs at n=1,2,3) and saves 8x
    at n=3, because the states expensive enough to hit it are the ones with nothing prunable in them.

    Call it on a folded graph: Compressor.load has already moved every final weight onto an ε arc into one final
    state, so a path that ends is costed and ranked against the paths that go on.
    """
    arcs = [[(a.ilabel, a.olabel, float(a.weight), a.nextstate) for a in f.arcs(q)] for q in f.states()]
    final = [f.final(q) != pynini.Weight.zero(f.weight_type()) for q in f.states()]

    def analyse(q):
        # prefixes are interned, so a group key is one int and no tuple is copied down the tree
        ipre, opre, groups, kept, pushed = {}, {}, {}, set(), 0
        heap = [Node(0.0, q, 0, 0, 0, -1)]
        while heap:
            w, s, d, ii, oi, first = heapq.heappop(heap)
            if d:
                # one path through an arc that is still undominated at n arcs, or at a final state, keeps it, so
                # everything else below that arc is dead weight
                if first in kept:
                    continue
                group = groups.setdefault(ii * len(arcs) + s, [set(), [], 0])
                cheap, pending, idx = group
                # k distinct cheaper outputs dominate every later member whatever it carries, so the group is done
                if len(cheap) >= k:
                    continue
                # popped cheapest first, so a prefix once below the threshold stays below it for the rest of the
                # group: each one moves into cheap once, which makes the test amortised O(1)
                while idx < len(pending) and pending[idx][0] < w - eps:
                    cheap.add(pending[idx][1])
                    idx += 1
                group[2] = idx
                pending.append((w, oi))
                if oi in cheap or len(cheap) >= k:
                    continue
                if d >= n or final[s]:
                    kept.add(first)
                    if len(kept) == len(arcs[q]):
                        return []
                    continue
            for j, (ai, ao, aw, nxt) in enumerate(arcs[s]):
                heapq.heappush(
                    heap,
                    Node(
                        w + aw,
                        nxt,
                        d + 1,
                        ipre.setdefault((ii << 32) + ai, len(ipre) + 1) if ai else ii,
                        opre.setdefault((oi << 32) + ao, len(opre) + 1) if ao else oi,
                        j if d == 0 else first,
                    ),
                )
                pushed += 1
                if pushed > cap:
                    return []
        return [j for j in range(len(arcs[q])) if j not in kept]

    split = [q for q in range(len(arcs)) if len(arcs[q]) > 1]
    if jobs == 1:
        found = [(q, analyse(q)) for q in split]
    else:
        # the states share nothing, and a forked worker inherits arcs and final instead of unpickling them
        global _analyse
        _analyse = analyse
        with multiprocessing.get_context("fork").Pool(None if jobs < 1 else jobs) as pool:
            found = pool.map(_worker, split, chunksize=64)

    drop = {q: set(js) for q, js in found if js}
    out = pynini.Fst()
    [out.add_state() for _ in range(len(arcs))]
    out.set_start(f.start())
    for q in range(len(arcs)):
        out.set_final(q, f.final(q))
        # only a state that lost an arc pays the per-arc test; the rest hand their arcs over as they are
        keep = [a for j, a in enumerate(arcs[q]) if j not in drop[q]] if q in drop else arcs[q]
        [out.add_arc(q, pynini.Arc(ai, ao, pynini.Weight(f.weight_type(), aw), nxt)) for ai, ao, aw, nxt in keep]
    return out.connect().arcsort("ilabel")


def tok_from(decoder):
    """
    The merged-label table a decoder (Compressor.decoder) encodes: byte string -> label. Each entry is a chain of
    arcs leaving the start state, the first reading the label, the rest reading nothing, and the last returning to
    the start state, so a chain is walked by following the one out-arc of each state it passes through.
    """
    s0, tok = decoder.start(), {}
    for a in decoder.arcs(s0):
        if a.ilabel < BASE:
            continue
        bs, q = bytes([a.olabel]) if a.olabel else b"", a.nextstate
        while q != s0:
            b = next(iter(decoder.arcs(q)))
            bs += bytes([b.olabel]) if b.olabel else b""
            q = b.nextstate
        tok[bs] = a.ilabel
    return tok


def chain(f, tok):
    indeg = [0] * f.num_states()
    for q in f.states():
        for a in f.arcs(q):
            indeg[a.nextstate] += 1
    zero = pynini.Weight.zero(f.weight_type())
    single = lambda s: indeg[s] == 1 and f.num_arcs(s) == 1 and f.final(s) == zero
    label = lambda bs: bs[0] if len(bs) == 1 else tok.setdefault(bytes(bs), BASE + len(tok))
    g = pynini.Fst()
    for _ in range(f.num_states()):
        g.add_state()
    g.set_start(f.start())
    for q in f.states():
        g.set_final(q, f.final(q))
        for a in f.arcs(q):
            o, w, t = ([a.olabel] if a.olabel else []), a.weight, a.nextstate
            while single(t):
                b = next(iter(f.arcs(t)))
                if b.ilabel != 0:
                    break
                o += [b.olabel] if b.olabel else []
                w, t = pynini.times(w, b.weight), b.nextstate
            g.add_arc(q, pynini.Arc(a.ilabel, label(o) if o else 0, w, t))
    g.connect()
    return g.arcsort("ilabel")


class Compressor:
    """
    Folds a grammar's output labels into merged ones and holds the table (tok) mapping each merged byte string to its
    label. Labels are handed out in order from BASE, so every graph a single Compressor folds shares one alphabet;
    decoders restored from a cache seed that table, and fold extends it rather than starting it over. conflict says
    the decoders disagreed -- one label for two byte strings, which only happens if they were built apart -- and the
    table was dropped, so the caller must rebuild rather than restore.
    """

    def __init__(self, *decoders):
        self.tok = {}
        [self.tok.update(tok_from(d)) for d in decoders if d is not None]
        self.conflict = len(set(self.tok.values())) != len(self.tok)
        if self.conflict:
            self.tok = {}

    def load(self, f, push):
        n = f.num_states()
        zero = pynini.Weight.zero(f.weight_type())
        # every final weight moves onto an ε arc into one new final state n, so former finals fold like any other state;
        # measured on fr/en: no inference cost, outputs change only where equal-cost paths tie
        self.start, self.final = f.start(), n
        self.arcs, self.states = [], [(set(), set()) for _ in range(n + 1)]
        for q in f.states():
            [self.add(q, a.ilabel, bytes([a.olabel]) if a.olabel else b"", a.weight, a.nextstate) for a in f.arcs(q)]
            if (w := f.final(q)) != zero:
                self.add(q, 0, b"", w, n)
        # a start state with in-arcs gets a fresh copy with none, so the old one pushes like any other state and the
        # copy keeps what OpenFst leaves as the initial weight
        if push and self.states[self.start][0]:
            s = len(self.states)
            self.states.append((set(), set()))
            [self.add(s, i, o, w, r) for _, i, o, w, r in [self.arcs[k] for k in sorted(self.states[self.start][1])]]
            self.start = s

    def add(self, p, i, o, w, r):
        k = len(self.arcs)
        self.arcs.append((p, i, o, w, r))
        self.states[r][0].add(k), self.states[p][1].add(k)

    def remove(self, k):
        p, _, _, _, r = self.arcs[k]
        self.arcs[k] = None
        self.states[r][0].discard(k), self.states[p][1].discard(k)

    def single_arc(self, ks):
        return len(ks) == 1

    def has_epsilon(self, ks):
        return any(self.arcs[k][1] == 0 for k in ks)

    def foldable(self, t):
        if self.states[t] is None or t in (self.start, self.final):
            return False
        inn, out = self.states[t]
        sizes = len(inn), len(out)
        if 0 in sizes or 1 not in sizes:
            return False
        if not inn.isdisjoint(out):
            return False
        small, big = sorted((inn, out), key=len)
        return not (any(self.arcs[k][1] for k in small) and any(self.arcs[k][1] for k in big))

    def merge(self, t):
        inn, out = self.states[t]
        touched = {self.arcs[a][0] for a in inn} | {self.arcs[b][4] for b in out}
        # arcs visited in ascending id, as fastarc.fold's ordered sets do, so both paths build the same FST
        outs = sorted(out)
        for a in sorted(inn):
            p, ia, oa, wa, _ = self.arcs[a]
            for b in outs:
                _, ib, ob, wb, r = self.arcs[b]
                self.add(p, ia or ib, oa + ob, pynini.times(wa, wb), r)
        [self.remove(k) for k in inn | out]
        self.states[t] = None
        return touched

    def push(self, t):
        # local label and weight pushing: the output prefix shared by every out-arc and the non-loop out-arcs' ⊕ (min)
        # weight move onto every non-loop in-arc; run to a fixpoint this equals OpenFst pushing toward the initial state.
        # A self-loop keeps its weight (it gains and loses the same potential) and its output rotates: the prefix comes
        # off the front and goes on the end, which is why the loop's own output is in the prefix
        if self.states[t] is None or t == self.final:
            return set()
        inn, out = self.states[t]
        loops = inn & out
        if not (inn - loops and out - loops):
            return set()
        c = os.path.commonprefix([self.arcs[k][2] for k in out])

        m = None
        for k in out - loops:
            m = self.arcs[k][3] if m is None else pynini.plus(m, self.arcs[k][3])
        # float residue from earlier pushes must not keep re-queueing the neighbours
        if abs(float(m)) < 1e-6:
            m = None

        for k in out:
            p, i, o, w, r = self.arcs[k]
            if k in loops:
                self.arcs[k] = (p, i, o[len(c) :] + c, w, r)
            else:
                self.arcs[k] = (p, i, o[len(c) :], w if m is None else pynini.divide(w, m), r)

        if not c and m is None:
            return set()

        for k in (inn := inn - loops):
            p, i, o, w, r = self.arcs[k]
            self.arcs[k] = (p, i, o + c, w if m is None else pynini.times(w, m), r)

        return {self.arcs[k][0] for k in inn}

    def fold(self, f, push=False):
        if CYTHON:
            return c_fold(f, self.tok, BASE, push)
        self.load(f, push)
        # phase 0 (one in, one out) and phase 1 (the single arc reads nothing) never put input on an arc that had none;
        # phase 2 does, and run first it blocks the cheaper folds next to it (ko ITN kept 2,706 of the 5,401 chain states)
        phases = [
            lambda t: all(self.single_arc(ks) for ks in self.states[t]),
            lambda t: any(self.single_arc(ks) and self.has_epsilon(ks) for ks in self.states[t]),
            lambda t: True,
        ]
        heap = [(0, q) for q in range(len(self.states))]
        while heap:
            k, t = heapq.heappop(heap)
            if push:
                [heapq.heappush(heap, (0, s)) for s in self.push(t)]
            if not self.foldable(t):
                continue
            if not phases[k](t):
                heapq.heappush(heap, (k + 1, t))
                continue
            [heapq.heappush(heap, (0, s)) for s in self.merge(t)]
        return self.rebuild()

    def rebuild(self):
        tok = self.tok
        label = lambda o: 0 if not o else o[0] if len(o) == 1 else tok.setdefault(o, BASE + len(tok))
        g = pynini.Fst()
        g.add_states(len(self.states))
        g.set_start(self.start)
        g.set_final(self.final)
        for q, s in enumerate(self.states):
            if s:
                [g.add_arc(q, pynini.Arc(i, label(o), w, r)) for _, i, o, w, r in (self.arcs[k] for k in sorted(s[1]))]
        g.connect()
        return g.arcsort("ilabel")

    def decoder(self):
        d = pynini.Fst()
        if CYTHON:
            n, *arcs = fill(list(self.tok.items()))
            d.add_states(n)
            d.set_start(0)
            d.set_final(0)
            add_arcs(d, *arcs)
            return d
        s0 = d.add_state()
        d.set_start(s0)
        d.set_final(s0)
        one = pynini.Weight.one(d.weight_type())
        for b in range(1, 256):
            d.add_arc(s0, pynini.Arc(b, b, one, s0))
        for bs, lab in self.tok.items():
            q = s0
            for i, c in enumerate(bs):
                nq = s0 if i == len(bs) - 1 else d.add_state()
                d.add_arc(q, pynini.Arc(lab if i == 0 else 0, c, one, nq))
                q = nq
        return d

    def compress(self, taggers, verbalizer, far_file, keep=None):
        graphs = {name: self.fold(f).optimize() for name, f in taggers.items()}
        graphs["vprime"] = self.fold(pynini.compose(self.decoder().arcsort("olabel"), verbalizer)).optimize()
        graphs["decode"] = self.decoder().arcsort("ilabel").optimize()
        graphs.update(keep or {})
        # a .far is read by binary search on its keys, so they must be written in sorted order or lookups miss
        with pynini.Far(far_file, "w") as far:
            for name in sorted(graphs):
                far[name] = graphs[name]
