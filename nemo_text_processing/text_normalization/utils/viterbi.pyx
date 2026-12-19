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

# distutils: language = c++
# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False

from libc.math cimport INFINITY
from libc.stdint cimport uint64_t
from libcpp.vector cimport vector

import mmap
import os
import struct

import pynini

from _pywrapfst cimport MutableFst


cdef extern from "fst/fstlib.h" namespace "fst" nogil:
    cdef cppclass TropicalWeight:
        float Value() const

    cdef cppclass StdArc:
        int ilabel
        int olabel
        TropicalWeight weight
        int nextstate

    cdef cppclass StdArcIteratorData "fst::ArcIteratorData<fst::StdArc>":
        StdArcIteratorData()
        const StdArc *arcs
        size_t narcs

    cdef cppclass StdMutableFst "fst::MutableFst<fst::StdArc>":
        int Start() const
        TropicalWeight Final(int) const
        int NumStates() const
        void InitArcIterator(int, StdArcIteratorData *) const


cdef extern from "fst/script/fst-class.h" namespace "fst::script" nogil:
    cdef cppclass MutableFstClassT "fst::script::MutableFstClass":
        StdMutableFst *GetStdMutableFst "GetMutableFst<fst::StdArc>"()


cdef struct Node:
    int prev
    int olabel


cdef class Walk:
    """
    One-best path of a byte string through a tropical FST: the string result of
    pynini.shortestpath(pynini.accep(text) @ fst), found by a Viterbi walk over the FST's own arcs, without building
    the composition. The FST must be ilabel-sorted and must not change while the Walk is alive.

    Args:
        fst: the graph
        depth: how many input bytes ahead an arc's target must be able to read before it is followed
        tok: Compressor.tok (merged byte string -> output label) for a folded graph, else None
        tables: path of a lookahead table file for this fst and depth: mapped if it exists, else built and written
            there. None to build in memory only.
    """

    cdef object fst
    cdef int n, depth, start, gen
    cdef vector[const StdArc *] arcs
    cdef vector[int] narcs
    cdef vector[int] neps
    cdef vector[float] final
    cdef vector[char] freach
    cdef vector[uint64_t] la
    cdef const char *frp
    cdef const uint64_t *lap
    cdef object mapped
    cdef vector[int] stamp
    cdef vector[int] slot
    cdef dict labels

    def __init__(self, MutableFst fst, int depth=2, dict tok=None, str tables=None):
        cdef StdMutableFst *g = (<MutableFstClassT *> fst._mfst.get()).GetStdMutableFst()
        cdef StdArcIteratorData data
        cdef int s, i, d, k, t
        cdef bint changed
        cdef const unsigned char[:] view
        if g == NULL:
            raise TypeError("not a standard-arc FST")
        if not fst.properties(pynini.I_LABEL_SORTED, True):
            raise ValueError("the FST must be ilabel-sorted")
        self.fst = fst
        self.n = g.NumStates()
        self.start = g.Start()
        self.depth = depth
        self.gen = 0
        self.labels = {lab: bs for bs, lab in (tok or {}).items()}
        self.arcs.resize(self.n)
        self.narcs.resize(self.n)
        self.neps.resize(self.n)
        self.final.resize(self.n)
        self.freach.resize(self.n)
        self.stamp.assign(self.n, 0)
        self.slot.resize(self.n)
        for s in range(self.n):
            g.InitArcIterator(s, &data)
            self.arcs[s] = data.arcs
            self.narcs[s] = data.narcs
            k = 0
            while k < <int> data.narcs and data.arcs[k].ilabel == 0:
                k += 1
            self.neps[s] = k
            self.final[s] = g.Final(s).Value()
            self.freach[s] = self.final[s] != INFINITY
        # table file: int64 n, int64 depth, neps int32[n], freach char[n], la uint64[n * depth * 4], sections padded
        # to 8 bytes; the same layout the Kaldi label view maps
        pad = (self.n + 7) // 8 * 8
        size = 16 + 5 * pad + 32 * self.n * max(depth, 1)
        if tables and os.path.exists(tables):
            with open(tables, "rb") as f:
                self.mapped = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            if len(self.mapped) != size or struct.unpack_from("<qq", self.mapped) != (self.n, max(depth, 1)):
                raise ValueError(f"{tables} was built for a different fst or depth")
            view = self.mapped
            self.frp = <const char *> &view[16 + 4 * pad]
            self.lap = <const uint64_t *> &view[16 + 5 * pad]
            return
        changed = True
        while changed:
            changed = False
            for s in range(self.n):
                if not self.freach[s]:
                    for i in range(self.neps[s]):
                        if self.freach[self.arcs[s][i].nextstate]:
                            self.freach[s] = 1
                            changed = True
                            break
        # la[(s * depth + d) * 4 + w]: 256-bit set of the bytes some path from s can read as its (d + 1)-th input byte
        self.la.assign(<size_t> self.n * max(depth, 1) * 4, 0)
        for d in range(depth):
            changed = True
            while changed:
                changed = False
                for s in range(self.n):
                    for i in range(self.narcs[s]):
                        t = self.arcs[s][i].nextstate
                        if i < self.neps[s]:
                            changed |= self._union(s, d, t, d)
                        elif d == 0:
                            changed |= self._add(s, self.arcs[s][i].ilabel)
                        else:
                            changed |= self._union(s, d, t, d - 1)
        self.frp = self.freach.data()
        self.lap = self.la.data()
        if tables:
            with open(tables, "xb") as f:
                f.write(struct.pack("<qq", self.n, max(depth, 1)))
                f.write((<char *> self.neps.data())[: 4 * self.n].ljust(4 * pad, b"\0"))
                f.write(self.freach.data()[: self.n].ljust(pad, b"\0"))
                f.write((<char *> self.la.data())[: 8 * self.la.size()])

    cdef bint _add(self, int s, int b) noexcept nogil:
        cdef size_t w = <size_t> s * self.depth * 4 + (b >> 6)
        cdef uint64_t m = (<uint64_t> 1) << (b & 63)
        if b > 255 or self.la[w] & m:
            return False
        self.la[w] |= m
        return True

    cdef bint _union(self, int s, int d, int t, int e) noexcept nogil:
        cdef size_t a = (<size_t> s * self.depth + d) * 4
        cdef size_t b = (<size_t> t * self.depth + e) * 4
        cdef int w
        cdef bint changed = False
        for w in range(4):
            if self.la[b + w] & ~self.la[a + w]:
                self.la[a + w] |= self.la[b + w]
                changed = True
        return changed

    cdef inline bint _viable(self, int t, const unsigned char *x, int p, int m) noexcept nogil:
        cdef int d = 0
        cdef int b
        if p >= m:
            return self.frp[t]
        while d < self.depth and p + d < m:
            b = x[p + d]
            if not (self.lap[(<size_t> t * self.depth + d) * 4 + (b >> 6)] >> (b & 63)) & 1:
                return False
            d += 1
        return True

    def best(self, str text):
        """The best output for text, or None if the FST has no path for it."""
        cdef bytes encoded = text.encode("utf-8")
        cdef const unsigned char *x = encoded
        cdef int m = len(encoded)
        cdef vector[int] S, B, S2, B2, work
        cdef vector[float] C, C2
        cdef vector[Node] nodes
        cdef Node nd
        cdef int p = 0
        cdef int i, j, s, t, lo, hi, mid, b, k, q
        cdef float c, cc, best
        cdef const StdArc *a
        if self.start < 0 or not self._viable(self.start, x, 0, m):
            return None
        nodes.push_back(Node(-1, 0))
        S.push_back(self.start)
        C.push_back(0)
        B.push_back(0)
        with nogil:
            while True:
                # epsilon closure at position p, re-relaxing improved states so negative weights (MIN_NEG_WEIGHT) stay exact
                self.gen += 1
                work.clear()
                for i in range(<int> S.size()):
                    self.stamp[S[i]] = self.gen
                    self.slot[S[i]] = i
                    work.push_back(i)
                k = 0
                while k < <int> work.size():
                    i = work[k]
                    k += 1
                    s = S[i]
                    for j in range(self.neps[s]):
                        a = &self.arcs[s][j]
                        t = a.nextstate
                        if not self._viable(t, x, p, m):
                            continue
                        cc = C[i] + a.weight.Value()
                        if self.stamp[t] == self.gen:
                            q = self.slot[t]
                            if cc < C[q]:
                                C[q] = cc
                                nodes.push_back(Node(B[i], a.olabel))
                                B[q] = nodes.size() - 1
                                work.push_back(q)
                        else:
                            self.stamp[t] = self.gen
                            self.slot[t] = S.size()
                            S.push_back(t)
                            C.push_back(cc)
                            nodes.push_back(Node(B[i], a.olabel))
                            B.push_back(nodes.size() - 1)
                            work.push_back(S.size() - 1)
                if p == m:
                    break
                b = x[p]
                self.gen += 1
                S2.clear()
                C2.clear()
                B2.clear()
                for i in range(<int> S.size()):
                    s = S[i]
                    lo = self.neps[s]
                    hi = self.narcs[s]
                    while lo < hi:
                        mid = (lo + hi) >> 1
                        if self.arcs[s][mid].ilabel < b:
                            lo = mid + 1
                        else:
                            hi = mid
                    while lo < self.narcs[s] and self.arcs[s][lo].ilabel == b:
                        a = &self.arcs[s][lo]
                        lo += 1
                        t = a.nextstate
                        if not self._viable(t, x, p + 1, m):
                            continue
                        cc = C[i] + a.weight.Value()
                        if self.stamp[t] == self.gen:
                            q = self.slot[t]
                            if cc < C2[q]:
                                C2[q] = cc
                                nodes.push_back(Node(B[i], a.olabel))
                                B2[q] = nodes.size() - 1
                        else:
                            self.stamp[t] = self.gen
                            self.slot[t] = S2.size()
                            S2.push_back(t)
                            C2.push_back(cc)
                            nodes.push_back(Node(B[i], a.olabel))
                            B2.push_back(nodes.size() - 1)
                S.swap(S2)
                C.swap(C2)
                B.swap(B2)
                p += 1
                if S.size() == 0:
                    break
        best = INFINITY
        j = -1
        if p == m:
            for i in range(<int> S.size()):
                c = C[i] + self.final[S[i]]
                if c < best:
                    best = c
                    j = B[i]
        if j < 0:
            return None
        olabels = []
        while j > 0:
            nd = nodes[j]
            if nd.olabel:
                olabels.append(nd.olabel)
            j = nd.prev
        out = bytearray()
        for lab in reversed(olabels):
            if lab < 256:
                out.append(lab)
            else:
                out += self.labels[lab]
        return out.decode("utf-8")
