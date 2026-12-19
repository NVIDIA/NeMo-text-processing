// farconst <in.far> <out.far>: copy an STTable FAR with every FST stored as an aligned ConstFst, so ntpk::far_graph
// can map it in place. Refuses to write over an existing file.
#include <sys/stat.h>
#include <cstdio>
#include "fst/const-fst.h"
#include "fst/extensions/far/far.h"

int main(int argc, char **argv) {
  struct stat st;
  if (stat(argv[2], &st) == 0) {
    fprintf(stderr, "%s exists, not overwriting\n", argv[2]);
    return 1;
  }
  FST_FLAGS_fst_align = true;
  std::unique_ptr<fst::FarReader<fst::StdArc>> r(fst::FarReader<fst::StdArc>::Open(argv[1]));
  std::unique_ptr<fst::FarWriter<fst::StdArc>> w(fst::FarWriter<fst::StdArc>::Create(argv[2], fst::FarType::STTABLE));
  if (!r || !w) return 1;
  for (; !r->Done(); r->Next()) {
    fst::ConstFst<fst::StdArc> c(*r->GetFst());
    w->Add(r->GetKey(), c);
    fprintf(stderr, "%s: %d states\n", r->GetKey().c_str(), c.NumStates());
  }
}
