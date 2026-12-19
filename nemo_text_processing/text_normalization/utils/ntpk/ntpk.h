// Byte-string decoding on NTP graphs with Kaldi's LatticeFasterOnlineDecoder, unmodified.
//
// Graph: shared and read-only. A ConstFst (mapped from the FAR when stored there as an aligned ConstFst) plus the
//   n-byte lookahead tables (mapped from the <far>.<key>.d<depth>.la sidecar, or built and written once) and the
//   per-state byte index (states with >= K byte arcs).
// View: what Kaldi decodes on; one per Decoder. It carries the decode's cursor (current byte, next input position,
//   step), so a View must never be shared between decoders or threads. The Graph can be.
// Decoder: drives Kaldi's protected per-frame steps itself so each step sees one contiguous arc range: the state's
//   epsilon arcs in the epsilon step, the current byte's arcs in the byte step, minus arcs whose target cannot read
//   the next input bytes.
#pragma once

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <deque>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "fst/const-fst.h"
#include "fst/rmepsilon.h"
#include "fst/shortest-path.h"
#include "fst/vector-fst.h"
#include "kaldi-decoder/csrc/lattice-faster-decoder.cc"
#include "kaldi-decoder/csrc/lattice-faster-online-decoder.cc"

namespace ntpk {

using fst::StdArc;
using G = fst::ConstFst<StdArc>;

// A class arc carries a set of input bytes instead of one: ilabel CLASS0 + id, with the set in cls as a 256-bit
// mask. It stands for every identity arc of its state that shared a target and weight -- a rho per character
// class, which a single rho cannot express, since these states accept a subset of the alphabet on purpose.
constexpr int CLASS0 = 1 << 16;

struct Graph {
  std::unique_ptr<G> g;
  int64_t n = 0, depth = 0;
  int exact = 0;  // >0: n-step exact walk on level 0 instead of the per-level masks
  const int *NE = nullptr;
  const char *FR = nullptr;
  const uint64_t *LA = nullptr;
  std::vector<int> ne_mem;
  std::vector<char> fr_mem;
  std::vector<uint64_t> la_mem;
  void *map = nullptr;
  size_t map_bytes = 0;
  std::vector<uint64_t> cls;   // 4 per class: the bytes a class arc stands for
  std::vector<uint8_t> mb;     // min byte steps from a state to a final one, 255 = more than the cap
  std::vector<int> idx;        // state -> offset table in off, or -1 (binary search)
  std::vector<uint16_t> off;   // 257 per indexed state: first byte arc with ilabel >= b, from the first byte arc

  Graph() = default;
  Graph(const Graph &) = delete;
  ~Graph() {
    if (map) munmap(map, map_bytes);
  }

  bool in_class(int label, int b) const {
    return (cls[(size_t)(label - CLASS0) * 4 + (b >> 6)] >> (b & 63)) & 1;
  }

  // class arcs sort above every byte, so they are the tail of an ilabel-sorted state
  void class_range(int s, const StdArc *a, size_t narcs, const StdArc **lo, const StdArc **hi) const {
    const StdArc *e = a + narcs;
    *lo = cls.empty() ? e
                      : std::lower_bound(a + NE[s], e, CLASS0, [](const StdArc &y, int l) { return y.ilabel < l; });
    *hi = e;
  }

  bool viable(int t, const unsigned char *x, int p, int m) const {
    if (!mb.empty() && mb[t] > m - p) return false;
    if (exact) return reads(t, x, p, m, exact);
    if (p >= m) return FR[t];
    for (int d = 0; d < depth && p + d < m; ++d) {
      int b = x[p + d];
      if (!((LA[((size_t)t * depth + d) * 4 + (b >> 6)] >> (b & 63)) & 1)) return false;
    }
    return true;
  }

  // the arcs of s reading byte b, as ArcIterator<View> finds them: the byte index when s has one, else a search
  void byte_range(int s, int b, const StdArc *a, size_t narcs, const StdArc **lo, const StdArc **hi) const {
    const int ne = NE[s];
    const int k = idx[s];
    if (k >= 0) {
      const uint16_t *o = off.data() + k;
      *lo = a + ne + o[b];
      *hi = a + ne + o[b + 1];
      return;
    }
    const StdArc *e = a + narcs;
    const StdArc *c = std::lower_bound(a + ne, e, b, [](const StdArc &y, int l) { return y.ilabel < l; });
    *lo = c;
    while (c < e && c->ilabel == b) ++c;
    *hi = c;
  }

  // Exact n-step lookahead: does some path from t read x[p..p+n-1]? The step is taken on the real byte before the
  // next test, so unlike viable's per-level masks no (b1,b2) pair is admitted that no single path carries. Only
  // level 0 of LA is read -- depth is a runtime argument here, not a table dimension. Epsilon arcs consume no
  // input, so they widen the frontier at the same budget; each level keeps its own visit stamps, since the
  // recursion re-enters while an outer closure is still being walked.
  bool reads(int t, const unsigned char *x, int p, int m, int n) const {
    if (p >= m) return FR[t];
    if (n <= 0) return true;
    const int b = x[p];
    if (!((LA[(size_t)t * depth * 4 + (b >> 6)] >> (b & 63)) & 1)) return false;
    if (n == 1) return true;
    thread_local std::vector<std::vector<int>> vis, stk;
    thread_local std::vector<int> tick;
    if ((int)vis.size() <= n) {
      vis.resize(n + 1);
      stk.resize(n + 1);
      tick.resize(n + 1, 0);
    }
    auto &seen = vis[n];
    auto &st = stk[n];
    if ((int)seen.size() < (int)this->n) seen.assign(this->n, 0);
    const int me = ++tick[n];
    st.clear();
    st.push_back(t);
    seen[t] = me;
    while (!st.empty()) {
      const int s = st.back();
      st.pop_back();
      fst::ArcIteratorData<StdArc> d;
      g->InitArcIterator(s, &d);
      const StdArc *a = d.arcs;
      const int ne = NE[s];
      for (int i = 0; i < ne; ++i) {
        const int u = a[i].nextstate;
        if (seen[u] != me) {
          seen[u] = me;
          st.push_back(u);
        }
      }
      const StdArc *lo, *hi;
      byte_range(s, b, a, d.narcs, &lo, &hi);
      for (const StdArc *q = lo; q < hi; ++q)
        if (reads(q->nextstate, x, p + 1, m, n - 1)) return true;
      class_range(s, a, d.narcs, &lo, &hi);
      for (const StdArc *q = lo; q < hi; ++q)
        if (in_class(q->ilabel, b) && reads(q->nextstate, x, p + 1, m, n - 1)) return true;
    }
    return false;
  }
};

// the FST stored under key in an STTable FAR: mapped in place if it was written as an aligned ConstFst, else read
// and converted. FarReader cannot map (it reads with an empty source path), so the entry is located from the
// STTable index directly.
inline std::unique_ptr<G> far_graph(const std::string &far, const std::string &key) {
  std::ifstream strm(far, std::ios::binary);
  int64_t num;
  strm.seekg(-(int)sizeof(int64_t), std::ios::end);
  fst::ReadType(strm, &num);
  std::vector<int64_t> pos(num);
  strm.seekg(-(int)sizeof(int64_t) * (num + 1), std::ios::end);
  for (auto &q : pos) fst::ReadType(strm, &q);
  for (int64_t q : pos) {
    strm.seekg(q);
    std::string k;
    fst::ReadType(strm, &k);
    if (k != key) continue;
    auto at = strm.tellg();
    fst::FstHeader hdr;
    hdr.Read(strm, far);
    strm.seekg(at);
    fst::FstReadOptions opts(far);
    std::unique_ptr<G> g;
    if (hdr.FstType() == "const") {
      opts.mode = fst::FstReadOptions::MAP;
      g.reset(G::Read(strm, opts));
    } else {
      std::unique_ptr<fst::VectorFst<StdArc>> v(fst::VectorFst<StdArc>::Read(strm, opts));
      if (v) g.reset(new G(*v));
    }
    if (!g || !g->Properties(fst::kILabelSorted, true)) {
      fprintf(stderr, "ntpk: %s in %s is unreadable or not ilabel-sorted\n", key.c_str(), far.c_str());
      exit(1);
    }
    return g;
  }
  fprintf(stderr, "ntpk: no %s in %s\n", key.c_str(), far.c_str());
  exit(1);
}

// table file: int64 n, int64 depth, neps int32[n], freach char[n], la uint64[n * depth * 4], sections padded to 8
inline void tables(Graph *gr, const std::string &path, int depth) {
  const G &f = *gr->g;
  int64_t n = gr->n = f.NumStates();
  gr->depth = depth;
  size_t pad = (n + 7) / 8 * 8, bytes = 16 + 5 * pad + 8 * (size_t)n * depth * 4;
  int fd = open(path.c_str(), O_RDONLY);
  if (fd >= 0) {
    struct stat st;
    fstat(fd, &st);
    void *p = (size_t)st.st_size == bytes ? mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0) : MAP_FAILED;
    close(fd);
    if (p == MAP_FAILED || ((int64_t *)p)[0] != n || ((int64_t *)p)[1] != depth) {
      fprintf(stderr, "ntpk: %s does not match the graph (states %ld, depth %d)\n", path.c_str(), (long)n, depth);
      exit(1);
    }
    gr->map = p;
    gr->map_bytes = bytes;
    gr->NE = (const int *)((char *)p + 16);
    gr->FR = (const char *)p + 16 + 4 * pad;
    gr->LA = (const uint64_t *)((char *)p + 16 + 5 * pad);
    return;
  }
  auto &ne = gr->ne_mem;
  auto &la = gr->la_mem;
  auto &fr = gr->fr_mem;
  ne.resize(n);
  fr.resize(n);
  la.assign((size_t)n * depth * 4, 0);
  for (int s = 0; s < n; ++s) {
    ne[s] = f.NumInputEpsilons(s);
    fr[s] = f.Final(s) != StdArc::Weight::Zero();
  }
  for (bool ch = true; ch;) {
    ch = false;
    for (int s = 0; s < n; ++s) {
      if (fr[s]) continue;
      fst::ArcIteratorData<StdArc> d;
      f.InitArcIterator(s, &d);
      for (int i = 0; i < ne[s]; ++i)
        if (fr[d.arcs[i].nextstate]) {
          fr[s] = 1;
          ch = true;
          break;
        }
    }
  }
  auto uni = [&](int s, int d, int t, int e) {
    bool c = false;
    for (int w = 0; w < 4; ++w) {
      uint64_t &a = la[((size_t)s * depth + d) * 4 + w];
      uint64_t b = la[((size_t)t * depth + e) * 4 + w];
      if (b & ~a) {
        a |= b;
        c = true;
      }
    }
    return c;
  };
  for (int dd = 0; dd < depth; ++dd)
    for (bool ch = true; ch;) {
      ch = false;
      for (int s = 0; s < n; ++s) {
        fst::ArcIteratorData<StdArc> d;
        f.InitArcIterator(s, &d);
        for (size_t i = 0; i < d.narcs; ++i) {
          int t = d.arcs[i].nextstate, b = d.arcs[i].ilabel;
          if ((int)i < ne[s]) {
            ch |= uni(s, dd, t, dd);
          } else if (dd == 0) {
            if (b >= CLASS0) {
              uint64_t *w = &la[(size_t)s * depth * 4];
              const uint64_t *mk = &gr->cls[(size_t)(b - CLASS0) * 4];
              for (int u = 0; u < 4; ++u)
                if (mk[u] & ~w[u]) {
                  w[u] |= mk[u];
                  ch = true;
                }
            } else {
              uint64_t &w = la[(size_t)s * depth * 4 + (b >> 6)];
              uint64_t k = 1ULL << (b & 63);
              if (b <= 255 && !(w & k)) {
                w |= k;
                ch = true;
              }
            }
          } else {
            ch |= uni(s, dd, t, dd - 1);
          }
        }
      }
    }
  gr->NE = ne.data();
  gr->FR = fr.data();
  gr->LA = la.data();
  std::vector<char> buf(bytes, 0);
  int64_t h[2] = {n, depth};
  memcpy(buf.data(), h, 16);
  memcpy(buf.data() + 16, ne.data(), 4 * n);
  memcpy(buf.data() + 16 + 4 * pad, fr.data(), n);
  memcpy(buf.data() + 16 + 5 * pad, la.data(), 8 * la.size());
  FILE *o = fopen(path.c_str(), "wbx");
  if (!o) {
    fprintf(stderr, "ntpk: cannot create %s\n", path.c_str());
    exit(1);
  }
  fwrite(buf.data(), 1, bytes, o);
  fclose(o);
}

// offsets past 65535 arcs would wrap uint16, so such states keep the binary search
inline void index(Graph *gr, int K) {
  const G &f = *gr->g;
  gr->idx.assign(gr->n, -1);
  gr->off.clear();
  if (K <= 0) return;
  for (int s = 0; s < gr->n; ++s) {
    fst::ArcIteratorData<StdArc> d;
    f.InitArcIterator(s, &d);
    int ne = gr->NE[s], na = (int)d.narcs - ne;
    if (na < K || na > 65535) continue;
    gr->idx[s] = gr->off.size();
    const StdArc *a = d.arcs + ne;
    int i = 0;
    for (int b = 0; b <= 256; ++b) {
      while (i < na && a[i].ilabel < b) ++i;
      gr->off.push_back(i);
    }
  }
}

inline void load_classes(Graph *gr, const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return;
  int64_t n = 0;
  f.read((char *)&n, sizeof(n));
  gr->cls.resize((size_t)n * 4);
  f.read((char *)gr->cls.data(), 8 * (std::streamsize)gr->cls.size());
}

// min byte steps to a final state, by 0-1 BFS backwards: input-epsilon arcs cost nothing, byte arcs cost one
inline void minbytes(Graph *gr) {
  const int n = (int)gr->n;
  std::vector<int> head(n + 1, 0);
  for (int s = 0; s < n; ++s) {
    fst::ArcIteratorData<StdArc> d;
    gr->g->InitArcIterator(s, &d);
    for (size_t i = 0; i < d.narcs; ++i) ++head[d.arcs[i].nextstate + 1];
  }
  for (int s = 0; s < n; ++s) head[s + 1] += head[s];
  std::vector<int> pre(head[n]), cost(head[n]);
  std::vector<int> fill(head.begin(), head.end() - 1);
  for (int s = 0; s < n; ++s) {
    fst::ArcIteratorData<StdArc> d;
    gr->g->InitArcIterator(s, &d);
    for (size_t i = 0; i < d.narcs; ++i) {
      const int j = fill[d.arcs[i].nextstate]++;
      pre[j] = s;
      cost[j] = d.arcs[i].ilabel ? 1 : 0;
    }
  }
  gr->mb.assign(n, 255);
  std::deque<int> dq;
  for (int s = 0; s < n; ++s)
    if (gr->g->Final(s) != StdArc::Weight::Zero()) {
      gr->mb[s] = 0;
      dq.push_back(s);
    }
  while (!dq.empty()) {
    const int v = dq.front();
    dq.pop_front();
    for (int j = head[v]; j < head[v + 1]; ++j) {
      const int c = gr->mb[v] + cost[j];
      if (c < 255 && c < gr->mb[pre[j]]) {
        gr->mb[pre[j]] = (uint8_t)c;
        if (cost[j])
          dq.push_back(pre[j]);
        else
          dq.push_front(pre[j]);
      }
    }
  }
}

inline std::unique_ptr<Graph> open_far(const std::string &far, const std::string &key, int depth, int K) {
  auto gr = std::make_unique<Graph>();
  gr->g = far_graph(far, key);
  load_classes(gr.get(), far + ".cls");
  const int walk = depth < 0 ? -depth : 0;
  const int levels = walk ? 1 : depth;
  tables(gr.get(), far + "." + key + ".d" + std::to_string(levels) + ".la", levels);
  gr->exact = walk;
  index(gr.get(), K);
  if (getenv("NTPK_MINBYTES")) minbytes(gr.get());
  return gr;
}

inline std::unique_ptr<Graph> open_fst(const std::string &fst_file, const std::string &tables_file, int depth, int K) {
  auto gr = std::make_unique<Graph>();
  std::unique_ptr<fst::VectorFst<StdArc>> v(fst::VectorFst<StdArc>::Read(fst_file));
  gr->g.reset(new G(*v));
  tables(gr.get(), tables_file, depth);
  index(gr.get(), K);
  return gr;
}

struct View {
  using Arc = StdArc;
  using StateId = int;
  using Weight = fst::TropicalWeight;
  const Graph *gr;
  int label = 0, phase = 2, p = 0, m = 0;  // phase 1: byte arcs only, 2: epsilon arcs only
  const unsigned char *x = nullptr;
  StateId Start() const { return gr->g->Start(); }
  Weight Final(StateId s) const { return gr->g->Final(s); }
  size_t NumInputEpsilons(StateId s) const { return gr->NE[s]; }
  std::string Type() const { return "ntpk-view"; }
};

}  // namespace ntpk

namespace fst {
template <>
class ArcIterator<ntpk::View> {
 public:
  ArcIterator(const ntpk::View &v, int s) : v_(v) {
    const ntpk::Graph &gr = *v.gr;
    ArcIteratorData<StdArc> d;
    gr.g->InitArcIterator(s, &d);
    const StdArc *a = d.arcs;
    int ne = gr.NE[s];
    ccur_ = cend_ = a + d.narcs;
    if (v.phase == 2) {
      cur_ = a;
      end_ = a + ne;
    } else {
      gr.class_range(s, a, d.narcs, &ccur_, &cend_);
      int k = gr.idx[s];
      if (k >= 0) {
        const uint16_t *o = gr.off.data() + k;
        cur_ = a + ne + o[v.label];
        end_ = a + ne + o[v.label + 1];
      } else {
        const StdArc *e = a + d.narcs;
        cur_ = std::lower_bound(a + ne, e, v.label, [](const StdArc &x, int l) { return x.ilabel < l; });
        end_ = cur_;
        while (end_ < e && end_->ilabel == v.label) ++end_;
      }
    }
    skip();
  }
  bool Done() const { return cur_ >= end_ && ccur_ >= cend_; }
  const StdArc &Value() const { return cur_ < end_ ? *cur_ : rw_; }
  void Next() {
    if (cur_ < end_)
      ++cur_;
    else
      ++ccur_;
    skip();
  }

 private:
  void skip() {
    while (cur_ < end_ && !v_.gr->viable(cur_->nextstate, v_.x, v_.p, v_.m)) ++cur_;
    if (cur_ < end_) return;
    while (ccur_ < cend_ &&
           !(v_.gr->in_class(ccur_->ilabel, v_.label) && v_.gr->viable(ccur_->nextstate, v_.x, v_.p, v_.m)))
      ++ccur_;
    if (ccur_ < cend_) {
      rw_ = *ccur_;
      rw_.ilabel = rw_.olabel = v_.label;
    }
  }
  const ntpk::View &v_;
  const StdArc *cur_, *end_, *ccur_, *cend_;
  StdArc rw_;
};
}  // namespace fst

namespace ntpk {

struct Zero : kaldi_decoder::DecodableInterface {
  int T = 0;
  float LogLikelihood(int32_t, int32_t) override { return 0; }
  bool IsLastFrame(int32_t f) const override { return f == T - 1; }
  int32_t NumFramesReady() const override { return T; }
  int32_t NumIndices() const override { return 255; }
};

inline kaldi_decoder::LatticeFasterDecoderConfig exact_config() {
  kaldi_decoder::LatticeFasterDecoderConfig c;
  c.beam = 1e9;
  c.lattice_beam = 1e9;
  c.max_active = std::numeric_limits<int32_t>::max();
  c.min_active = 0;
  c.prune_interval = 1 << 30;
  c.determinize_lattice = false;
  return c;
}

struct ViewHolder {
  View v;
};

class Decoder : private ViewHolder, public kaldi_decoder::LatticeFasterOnlineDecoderTpl<View> {
  using Base = kaldi_decoder::LatticeFasterOnlineDecoderTpl<View>;

 public:
  explicit Decoder(const Graph &gr, const kaldi_decoder::LatticeFasterDecoderConfig &c = exact_config())
      : ViewHolder{View{&gr}}, Base(v, c) {}

  // one-best output labels by token traceback; false if x has no path
  bool best(const std::string &x, std::vector<int> *ol, float *cost = nullptr) {
    ol->clear();
    if (!run(x)) return false;
    float fc = 0;
    auto it = BestPathEnd(true, &fc);
    if (it.Done()) return false;
    float c = fc;
    while (!it.Done()) {
      fst::LatticeArc arc;
      it = TraceBackBestPath(it, &arc);
      c += arc.weight.Value1() + arc.weight.Value2();
      if (arc.olabel) ol->push_back(arc.olabel);
    }
    std::reverse(ol->begin(), ol->end());
    if (cost) *cost = c;
    return true;
  }

  // the n cheapest distinct output label strings, as pynini's rewrite_lattice + lattice_to_nshortest
  bool nbest(const std::string &x, int n, std::vector<std::pair<float, std::vector<int>>> *out) {
    out->clear();
    if (!run(x)) return false;
    fst::Lattice raw;
    GetRawLattice(&raw, true);
    fst::VectorFst<StdArc> g;
    for (int s = 0; s < raw.NumStates(); ++s) g.AddState();
    g.SetStart(raw.Start());
    for (int s = 0; s < raw.NumStates(); ++s) {
      auto f = raw.Final(s);
      if (f != fst::LatticeWeight::Zero()) g.SetFinal(s, f.Value1() + f.Value2());
      for (fst::ArcIterator<fst::Lattice> a(raw, s); !a.Done(); a.Next()) {
        const auto &r = a.Value();
        g.AddArc(s, StdArc(r.olabel, r.olabel, r.weight.Value1() + r.weight.Value2(), r.nextstate));
      }
    }
    fst::RmEpsilon(&g);
    fst::VectorFst<StdArc> b;
    fst::ShortestPath(g, &b, n, true);
    if (b.Start() < 0) return false;
    std::vector<std::tuple<int, float, std::vector<int>>> stack{{b.Start(), 0.0f, {}}};
    while (!stack.empty()) {
      auto [s, c, o] = stack.back();
      stack.pop_back();
      if (b.Final(s) != StdArc::Weight::Zero()) out->push_back({c + b.Final(s).Value(), o});
      for (fst::ArcIterator<fst::VectorFst<StdArc>> a(b, s); !a.Done(); a.Next()) {
        auto o2 = o;
        if (a.Value().olabel) o2.push_back(a.Value().olabel);
        stack.push_back({a.Value().nextstate, c + a.Value().weight.Value(), o2});
      }
    }
    std::sort(out->begin(), out->end(), [](auto &l, auto &r) { return l.first < r.first; });
    return true;
  }

 private:
  bool run(const std::string &x) {
    z_.T = x.size();
    v.x = (const unsigned char *)x.data();
    v.m = x.size();
    v.p = 0;
    v.phase = 2;
    InitDecoding();
    for (size_t t = 0; t < x.size(); ++t) {
      v.label = (unsigned char)x[t];
      v.p = t + 1;
      if (NumFramesDecoded() % config_.prune_interval == 0) PruneActiveTokens(config_.lattice_beam * config_.prune_scale);
      v.phase = 1;
      float c = ProcessEmitting(&z_);
      v.phase = 2;
      ProcessNonemitting(c);
    }
    return ReachedFinal();
  }
  Zero z_;
};

}  // namespace ntpk
