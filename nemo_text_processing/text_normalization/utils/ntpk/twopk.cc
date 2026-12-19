// ntpk for the two-pass tagger: one decoder per FAR key, one shared token map for folded output labels.
#include "ntpk.h"

struct H {
  std::unique_ptr<ntpk::Graph> gr;
  std::unique_ptr<ntpk::Decoder> dec;
  std::vector<int> ol;
  std::string x;
};

extern "C" {
void *tp_tok(const char *path) {
  auto *tok = new std::unordered_map<int, std::string>;
  std::ifstream f(path);
  std::string line;
  while (std::getline(f, line)) {
    auto t = line.find('\t');
    std::string hx = line.substr(t + 1), bs;
    for (size_t i = 0; i + 1 < hx.size(); i += 2) bs.push_back((char)std::stoi(hx.substr(i, 2), nullptr, 16));
    (*tok)[std::stoi(line.substr(0, t))] = bs;
  }
  return tok;
}

void *tp_open(const char *far, const char *key, int depth, int K) {
  auto *h = new H;
  h->gr = ntpk::open_far(far, key, depth, K);
  h->dec.reset(new ntpk::Decoder(*h->gr));
  return h;
}

int tp_best(void *p, void *t, const unsigned char *in, int n, unsigned char *out, int cap) {
  auto *h = static_cast<H *>(p);
  auto *tok = static_cast<std::unordered_map<int, std::string> *>(t);
  h->x.assign((const char *)in, n);
  if (!h->dec->best(h->x, &h->ol)) return -1;
  int m = 0;
  for (int l : h->ol) {
    if (l < 256) {
      if (m + 1 > cap) return -1;
      out[m++] = (unsigned char)l;
      continue;
    }
    const std::string &s = tok->at(l);
    if (m + (int)s.size() > cap) return -1;
    memcpy(out + m, s.data(), s.size());
    m += s.size();
  }
  return m;
}
}
