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
# cython: language_level=3, boundscheck=False, wraparound=False

from cpython.array cimport array, clone
from cython.operator cimport dereference as deref
from libc.math cimport INFINITY, fabs
from libcpp.algorithm cimport sort, unique
from libcpp.pair cimport pair
from libcpp.queue cimport priority_queue
from libcpp.set cimport set as cset
from libcpp.string cimport string
from libcpp.unordered_map cimport unordered_map
from libcpp.vector cimport vector

import pynini

from _pywrapfst cimport MutableFst


cdef extern from "fst/fstlib.h" namespace "fst" nogil:
    cdef cppclass TropicalWeight:
        TropicalWeight()
        TropicalWeight(float)
        float Value() const

        @staticmethod
        TropicalWeight One()

    cdef cppclass StdArc:
        StdArc(int, int, TropicalWeight, int)
        int ilabel
        int olabel
        TropicalWeight weight
        int nextstate

    cdef cppclass StdMutableFst "fst::MutableFst<fst::StdArc>":
        int Start() const
        TropicalWeight Final(int) const
        int NumStates() const
        void AddArc(int, const StdArc &)
        void AddStates(size_t)
        void SetStart(int)
        void SetFinal(int, TropicalWeight)

    cdef cppclass StdArcIterator "fst::ArcIterator<fst::MutableFst<fst::StdArc>>":
        StdArcIterator(const StdMutableFst &, int)
        bint Done() const
        void Next()
        const StdArc &Value() const


cdef extern from "fst/script/fst-class.h" namespace "fst::script" nogil:
    cdef cppclass MutableFstClassT "fst::script::MutableFstClass":
        StdMutableFst *GetStdMutableFst "GetMutableFst<fst::StdArc>"()


def add_arcs(MutableFst f, const int[:] src, const int[:] ilab, const int[:] olab, const int[:] dst):
    # pywrapfst's add_arc goes through Python and the type-erased MutableFstClass per arc (~0.36 us); this is one C++ loop
    cdef StdMutableFst *m = (<MutableFstClassT *> f._mfst.get()).GetStdMutableFst()
    if m == NULL:
        raise TypeError("not a standard-arc FST")
    cdef Py_ssize_t k, n = src.shape[0]
    cdef TropicalWeight one = TropicalWeight.One()
    with nogil:
        for k in range(n):
            m.AddArc(src[k], StdArc(ilab[k], olab[k], one, dst[k]))


def fill(list items):
    cdef Py_ssize_t total = 255, k = 0, i, m
    cdef bytes bs
    for bs, _ in items:
        total += len(bs)
    cdef array tmpl = array("i")
    cdef array src = clone(tmpl, total, False), il = clone(tmpl, total, False)
    cdef array ol = clone(tmpl, total, False), dst = clone(tmpl, total, False)
    cdef int *s = src.data.as_ints
    cdef int *a = il.data.as_ints
    cdef int *o = ol.data.as_ints
    cdef int *d = dst.data.as_ints
    cdef int nxt = 1, q, lab
    cdef const unsigned char *p
    for k in range(255):
        s[k], a[k], o[k], d[k] = 0, k + 1, k + 1, 0
    k = 255
    for bs, lab in items:
        p = bs
        m = len(bs)
        q = 0
        for i in range(m):
            s[k] = q
            a[k] = lab if i == 0 else 0
            o[k] = p[i]
            if i == m - 1:
                d[k] = 0
            else:
                d[k] = nxt
                q = nxt
                nxt += 1
            k += 1
    return nxt, src, il, ol, dst


cdef StdMutableFst *std_fst(MutableFst f) except NULL:
    cdef StdMutableFst *m = (<MutableFstClassT *> f._mfst.get()).GetStdMutableFst()
    if m == NULL:
        raise TypeError("not a standard-arc FST")
    return m


def fold(MutableFst f, dict tok, int base, bint push=False):
    # C++ port of Compressor.fold; arc-id sets are ordered, so arcs are visited in ascending id order
    cdef StdMutableFst *m = std_fst(f)
    cdef int n = m.NumStates(), start = m.Start(), final = n
    cdef int q, ph, t, k, a, b, p, r, lab
    cdef size_t ni, no, i
    cdef float w
    cdef bint ok, reweight
    cdef size_t nc, j
    cdef vector[int] prefix
    cdef vector[int] src, ilab, dst, o, ins, outs, touched
    cdef vector[float] wt
    cdef vector[vector[int]] arc_out
    cdef vector[cset[int]] inn, out
    cdef vector[char] dead
    cdef cset[int] *small
    cdef cset[int] *big
    cdef StdArcIterator *it
    cdef const StdArc *arc
    inn.resize(n + 1)
    out.resize(n + 1)
    dead.resize(n + 1, 0)
    for q in range(n):
        it = new StdArcIterator(m[0], q)
        while not it.Done():
            arc = &it.Value()
            k = src.size()
            o.clear()
            if arc.olabel:
                o.push_back(arc.olabel)
            src.push_back(q)
            ilab.push_back(arc.ilabel)
            arc_out.push_back(o)
            wt.push_back(arc.weight.Value())
            dst.push_back(arc.nextstate)
            inn[arc.nextstate].insert(k)
            out[q].insert(k)
            it.Next()
        del it
        w = m.Final(q).Value()
        if w != INFINITY:
            k = src.size()
            o.clear()
            src.push_back(q)
            ilab.push_back(0)
            arc_out.push_back(o)
            wt.push_back(w)
            dst.push_back(final)
            inn[final].insert(k)
            out[q].insert(k)
    # a start state with in-arcs gets a fresh copy with none, as Compressor.load
    if push and inn[start].size():
        q = n + 1
        inn.resize(n + 2)
        out.resize(n + 2)
        dead.resize(n + 2, 0)
        ins.assign(out[start].begin(), out[start].end())
        for a in ins:
            k = src.size()
            o = arc_out[a]
            src.push_back(q)
            ilab.push_back(ilab[a])
            arc_out.push_back(o)
            wt.push_back(wt[a])
            dst.push_back(dst[a])
            inn[dst[k]].insert(k)
            out[q].insert(k)
        start = q
    # max-heap on (-phase, -state) pops the lowest phase, then the lowest state id, like heapq on (phase, state)
    cdef priority_queue[pair[int, int]] heap
    cdef pair[int, int] top
    for q in range(inn.size()):
        heap.push(pair[int, int](0, -q))
    while not heap.empty():
        top = heap.top()
        heap.pop()
        ph, t = -top.first, -top.second
        # local label and weight pushing, as Compressor.push; skipped at the final state and when t has no non-loop
        # in-arc or out-arc
        if push and not dead[t] and t != final:
            ok = False
            for a in inn[t]:
                if src[a] != t:
                    ok = True
                    break
            if ok:
                ok = False
                for b in out[t]:
                    if dst[b] != t:
                        ok = True
                        break
            if ok:
                a = deref(out[t].begin())
                nc = arc_out[a].size()
                w = INFINITY
                for b in out[t]:
                    j = 0
                    while j < nc and j < arc_out[b].size() and arc_out[b][j] == arc_out[a][j]:
                        j += 1
                    nc = j
                    if dst[b] != t and wt[b] < w:
                        w = wt[b]
                reweight = fabs(w) >= 1e-6
                prefix.assign(arc_out[a].begin(), arc_out[a].begin() + nc)
                for b in out[t]:
                    arc_out[b].erase(arc_out[b].begin(), arc_out[b].begin() + nc)
                    if dst[b] == t:
                        arc_out[b].insert(arc_out[b].end(), prefix.begin(), prefix.end())
                    elif reweight:
                        wt[b] = wt[b] - w
                if nc or reweight:
                    for a in inn[t]:
                        if src[a] == t:
                            continue
                        arc_out[a].insert(arc_out[a].end(), prefix.begin(), prefix.end())
                        if reweight:
                            wt[a] = wt[a] + w
                        heap.push(pair[int, int](0, -src[a]))
        if dead[t] or t == start or t == final:
            continue
        ni, no = inn[t].size(), out[t].size()
        if ni == 0 or no == 0 or (ni != 1 and no != 1):
            continue
        small = &inn[t] if ni <= no else &out[t]
        big = &out[t] if ni <= no else &inn[t]
        ok = True
        for a in small[0]:
            if big.count(a):
                ok = False
                break
        if not ok:
            continue
        for a in small[0]:
            if ilab[a]:
                for b in big[0]:
                    if ilab[b]:
                        ok = False
                        break
                break
        if not ok:
            continue
        if ph == 0:
            ok = ni == 1 and no == 1
        elif ph == 1:
            ok = (ni == 1 and ilab[deref(inn[t].begin())] == 0) or (no == 1 and ilab[deref(out[t].begin())] == 0)
        if not ok:
            heap.push(pair[int, int](-(ph + 1), -t))
            continue
        ins.clear()
        outs.clear()
        touched.clear()
        for a in inn[t]:
            ins.push_back(a)
            touched.push_back(src[a])
        for b in out[t]:
            outs.push_back(b)
            touched.push_back(dst[b])
        for a in ins:
            for b in outs:
                k = src.size()
                p, r = src[a], dst[b]
                o = arc_out[a]
                o.insert(o.end(), arc_out[b].begin(), arc_out[b].end())
                src.push_back(p)
                ilab.push_back(ilab[a] if ilab[a] else ilab[b])
                arc_out.push_back(o)
                wt.push_back(wt[a] + wt[b])
                dst.push_back(r)
                inn[r].insert(k)
                out[p].insert(k)
        for a in ins:
            inn[dst[a]].erase(a)
            out[src[a]].erase(a)
        for b in outs:
            inn[dst[b]].erase(b)
            out[src[b]].erase(b)
        dead[t] = 1
        sort(touched.begin(), touched.end())
        touched.erase(unique(touched.begin(), touched.end()), touched.end())
        for q in touched:
            heap.push(pair[int, int](0, -q))
    g = pynini.Fst()
    cdef StdMutableFst *gm = std_fst(g)
    gm.AddStates(inn.size())
    gm.SetStart(start)
    gm.SetFinal(final, TropicalWeight.One())
    cdef string key
    for q in range(inn.size()):
        if dead[q]:
            continue
        for k in out[q]:
            if arc_out[k].size() == 0:
                lab = 0
            elif arc_out[k].size() == 1:
                lab = arc_out[k][0]
            else:
                key.clear()
                for i in range(arc_out[k].size()):
                    key.push_back(<char> arc_out[k][i])
                lab = tok.setdefault(<bytes> key, base + len(tok))
            gm.AddArc(q, StdArc(ilab[k], lab, TropicalWeight(wt[k]), dst[k]))
    g.connect()
    return g.arcsort("ilabel")


def merge(list arcs, list states, Py_ssize_t t):
    # Compressor.merge with add/remove inlined; same set iteration order, so identical arc ids
    cdef set inn, out, touched
    cdef tuple x, y
    cdef Py_ssize_t k
    inn, out = states[t]
    touched = {(<tuple> arcs[a])[0] for a in inn} | {(<tuple> arcs[b])[4] for b in out}
    for a in inn:
        x = arcs[a]
        p, ia, oa, wa = x[0], x[1], x[2], x[3]
        for b in out:
            y = arcs[b]
            k = len(arcs)
            arcs.append((p, ia or y[1], oa + y[2], pynini.times(wa, y[3]), y[4]))
            (<set> (<tuple> states[y[4]])[0]).add(k)
            (<set> (<tuple> states[p])[1]).add(k)
    for k in inn | out:
        x = arcs[k]
        arcs[k] = None
        (<set> (<tuple> states[x[4]])[0]).discard(k)
        (<set> (<tuple> states[x[0]])[1]).discard(k)
    states[t] = None
    return touched


cdef extern from *:
    """
    // the Python prune pops a (weight, state, depth, inputs, outputs, first) tuple, so ties among equal-weight
    // prefixes break on the fields after the weight; a std::priority_queue is a max-heap, hence the reversal
    struct PKey {
        double w;
        int s, d, ii, oi, first;
        bool operator<(const PKey &o) const {
            if (w != o.w) return w > o.w;
            if (s != o.s) return s > o.s;
            if (d != o.d) return d > o.d;
            if (ii != o.ii) return ii > o.ii;
            if (oi != o.oi) return oi > o.oi;
            return first > o.first;
        }
    };
    """
    cdef cppclass PKey:
        PKey()
        double w
        int s
        int d
        int ii
        int oi
        int first


def prune(MutableFst f, int n, int k=1, int cap=20000, double eps=1e-3):
    # C++ port of far_compress.prune: from each state with more than one arc, enumerate the paths of up to n arcs
    # cheapest-first and group their prefixes by the input read and the state reached. A prefix is dominated when a
    # strictly cheaper one of its group carries the same output, or when k strictly cheaper ones carry distinct
    # outputs; an arc goes only when every path through it is dominated within n arcs.
    cdef StdMutableFst *m = std_fst(f)
    cdef int ns = m.NumStates()
    cdef int q, j, g, deg, nkept, idx, pushed
    cdef long long key
    cdef double w
    cdef bint bail
    cdef StdArcIterator *it
    cdef const StdArc *arc
    cdef vector[int] off, ilab, olab, nxt
    cdef vector[float] wt
    cdef vector[bint] final, kept
    cdef priority_queue[PKey] pq
    cdef PKey nd, nxtk
    cdef unordered_map[long long, int] ipre, opre, gid
    cdef unordered_map[long long, int].iterator hit
    cdef vector[cset[int]] gcheap
    cdef vector[vector[pair[double, int]]] gpend
    cdef vector[int] gidx
    cdef vector[int] drop
    if k < 1:
        k = 1
    # one flat CSR copy of the graph, so the enumeration never touches an arc iterator again
    off.push_back(0)
    for q in range(ns):
        final.push_back(m.Final(q).Value() != INFINITY)
        it = new StdArcIterator(m[0], q)
        while not it.Done():
            arc = &it.Value()
            ilab.push_back(arc.ilabel)
            olab.push_back(arc.olabel)
            wt.push_back(arc.weight.Value())
            nxt.push_back(arc.nextstate)
            it.Next()
        del it
        off.push_back(<int> ilab.size())
    for q in range(ns):
        deg = off[q + 1] - off[q]
        if deg < 2:
            continue
        ipre.clear()
        opre.clear()
        gid.clear()
        gcheap.clear()
        gpend.clear()
        gidx.clear()
        pq = priority_queue[PKey]()
        kept.assign(deg, False)
        nkept = 0
        pushed = 0
        bail = False
        nd.w, nd.s, nd.d, nd.ii, nd.oi, nd.first = 0.0, q, 0, 0, 0, -1
        pq.push(nd)
        while not pq.empty():
            nd = pq.top()
            pq.pop()
            w = nd.w
            if nd.d:
                # one path through an arc that is still undominated at n arcs, or at a final state, keeps it, so
                # everything else below that arc is dead weight
                if kept[nd.first]:
                    continue
                key = <long long> nd.ii * ns + nd.s
                hit = gid.find(key)
                if hit == gid.end():
                    g = <int> gcheap.size()
                    gid[key] = g
                    gcheap.push_back(cset[int]())
                    gpend.push_back(vector[pair[double, int]]())
                    gidx.push_back(0)
                else:
                    g = deref(hit).second
                # k distinct cheaper outputs dominate every later member whatever it carries, so the group is done
                if <int> gcheap[g].size() >= k:
                    continue
                # popped cheapest first, so a prefix once below the threshold stays below it for the rest of the
                # group: each one moves into cheap once, which makes the test amortised O(1)
                idx = gidx[g]
                while idx < <int> gpend[g].size() and gpend[g][idx].first < w - eps:
                    gcheap[g].insert(gpend[g][idx].second)
                    idx += 1
                gidx[g] = idx
                gpend[g].push_back(pair[double, int](w, nd.oi))
                if gcheap[g].count(nd.oi) or <int> gcheap[g].size() >= k:
                    continue
                if nd.d >= n or final[nd.s]:
                    kept[nd.first] = True
                    nkept += 1
                    if nkept == deg:
                        break
                    continue
            for j in range(off[nd.s], off[nd.s + 1]):
                nxtk.w = w + <double> wt[j]
                nxtk.s = nxt[j]
                nxtk.d = nd.d + 1
                nxtk.ii = nd.ii
                nxtk.oi = nd.oi
                nxtk.first = j - off[nd.s] if nd.d == 0 else nd.first
                if ilab[j]:
                    key = (<long long> nd.ii << 32) + ilab[j]
                    hit = ipre.find(key)
                    if hit == ipre.end():
                        nxtk.ii = <int> ipre.size() + 1
                        ipre[key] = nxtk.ii
                    else:
                        nxtk.ii = deref(hit).second
                if olab[j]:
                    key = (<long long> nd.oi << 32) + olab[j]
                    hit = opre.find(key)
                    if hit == opre.end():
                        nxtk.oi = <int> opre.size() + 1
                        opre[key] = nxtk.oi
                    else:
                        nxtk.oi = deref(hit).second
                pq.push(nxtk)
                pushed += 1
                if pushed > cap:
                    # a state whose enumeration passes cap nodes is left alone; the bound costs nothing on the en
                    # tagger, and the states expensive enough to hit it are the ones with nothing prunable in them
                    bail = True
                    break
            if bail:
                break
        if bail or nkept == deg:
            continue
        for j in range(deg):
            if not kept[j]:
                drop.push_back(off[q] + j)
    out = pynini.Fst()
    cdef StdMutableFst *gm = std_fst(out)
    gm.AddStates(ns)
    gm.SetStart(m.Start())
    idx = 0
    for q in range(ns):
        gm.SetFinal(q, m.Final(q))
        for j in range(off[q], off[q + 1]):
            if idx < <int> drop.size() and drop[idx] == j:
                idx += 1
                continue
            gm.AddArc(q, StdArc(ilab[j], olab[j], TropicalWeight(wt[j]), nxt[j]))
    out.connect()
    return out.arcsort("ilabel")
