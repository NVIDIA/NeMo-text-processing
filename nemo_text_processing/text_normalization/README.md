# Text Normalization and Inverse Text Normalization

Text Normalization converts text from written form into its verbalized form, e.g. "123" -> "one hundred twenty three".
Inverse Text Normalization converts text from spoken form into written form, e.g. "one hundred twenty three" -> "123".
Both are the same `Normalizer`, built from a config in `configs/text_normalization` or `configs/inverse_text_normalization`.

See [NeMo documentation](https://docs.nvidia.com/deeplearning/nemo/user-guide/docs/en/stable/nlp/text_normalization/wfst/wfst_text_normalization.html) for details.

Tutorial with an overview of the package capabilities: [Text_(Inverse)_Normalization.ipynb](https://colab.research.google.com/github/NVIDIA/NeMo-text-processing/blob/main/tutorials/text_processing/Text_(Inverse)_Normalization.ipynb)

Tutorial on how to customize the underlying grammars: [WFST_Tutorial.ipynb](https://colab.research.google.com/github/NVIDIA/NeMo-text-processing/blob/main/tutorials/text_processing/WFST_Tutorial.ipynb)


## Command line

The package installs `normalize` (and `inverse_normalize`, the same CLI over the ITN configs). Words that are not a
flag or a `key=value` override are the text; every config key can be overridden, keys only the schema defines with
`++` (e.g. `++runtime=kaldi`):

```
normalize It cost $20 on Jan. 5, 2021                       # en, the default
normalize --lang de Es kostet 20 Euro cache_dir=/tmp/tn     # cache_dir: build the grammars once and reuse them
normalize input_file=in.txt output_file=out.txt
```

### Streaming

`--stream` normalizes text as it arrives. On a terminal it is a REPL that normalizes typing in real time: the line
shows what is settled, normalized, then dimmed the typed text still being read, then the stream's numbers for the
last keystroke (push time, bytes typed but not yet released, live spanner states, transitions built). Enter ends the
line and prints its totals; backspace edits what is not yet released; Ctrl-D on an empty line quits. Piped input is
streamed instead, each released piece printed as it comes, one line at a time, with the totals on stderr:

```
normalize --stream cache_dir=/tmp/tn
tail -f captions.txt | normalize --stream cache_dir=/tmp/tn
```

The stream reads through the spanner one byte at a time and releases the output every surviving reading agrees on as
soon as it agrees: plain text as it stands, each span through the normalizer once its closing mark is agreed. An open
span is held until its class and extent are both settled, typically a few bytes. It needs `spanner: true`.

## Configuration

Besides the grammars (`normalizer.taggers`, `normalizer.verbalizers`), a TN config sets how they are built and run
(`configs/text_normalization/schema.py` has the defaults):

- `spanner`: build the span acceptor, which marks each class's span in the input as `\x01<class byte>...\x03`. The
  tagger is then routed: each class reads only a span marked for it, and the text between spans passes through
  untagged, so nothing is classified twice.
- `fuse`: compose each class's tagger with its verbalizer where every field order the tagger emits is one the
  verbalizer reads and no input is lost; a fused class leaves the tagger as spoken text and skips the permutation
  search.
- `compress.tokenize`: fold each graph's output labels into merged labels (`utils/far_compress.py`), mapped back by
  one shared decoder after the shortest path.
- `runtime`: `pynini` (shortest path in OpenFst) or `kaldi`, Kaldi's lattice decoder over the same graphs
  (`utils/ntpk`). The Kaldi runtime opens its graphs from `cache_dir`'s .far files, or from a temporary one without
  a cache_dir; build its library once with

  ```
  g++ -O3 -std=c++17 -shared -fPIC utils/ntpk/twopk.cc -Iutils/ntpk -I<openfst>/include -I<kaldi-decoder> \
      -I<kaldifst> -L<openfst>/lib -lfst -Wl,-rpath,<openfst>/lib -o utils/ntpk/libtwopk.so
  ```

Token groups in the tagger's output are written `\x01 ... \x02`, not `tokens { ... }`. A line is verbalized and
post-processed in one decode (`verbalize_post`) when every group on it is in an order the verbalizer reads; otherwise
its groups are permuted (`utils/field_permute.py`, in Cython when `fastperm` is built) and verbalized one split at a
time.
