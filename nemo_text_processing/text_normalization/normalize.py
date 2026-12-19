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

import ctypes
import itertools
import json
import os
import re
import tempfile
from functools import cached_property
from pathlib import Path
from typing import List, Optional

import orjson
import pynini
import regex
from hydra.utils import get_class
from joblib import Parallel, delayed
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from nemo_text_processing import logger
from nemo_text_processing.text_normalization.base.graph_utils import SPAN_CLASS_BYTES, GraphFst, PostProcessFst
from nemo_text_processing.text_normalization.utils.far_compress import Compressor, tok_from
from nemo_text_processing.text_normalization.utils.field_permute import PermutationGenerator, build_trie
from nemo_text_processing.text_normalization.utils.normalize_utils import (
    Decoder,
    PunctProcessor,
    additional_split,
    build_grammars,
    restore,
    restore_decoder,
    with_data_hash,
    write_far,
)

# the Kaldi runtime's lookahead depth and beam, as the kaldi benchmarks ran them (utils/ntpk)
NTPK_DEPTH, NTPK_K = 2, 16


class Normalizer:
    """
    Converts text from written to spoken form, e.g. for TTS preprocessing: tags the text, verbalizes each token group
    in the first field order the verbalizer accepts, and post-processes the sentence.

    With compress its graphs output merged labels rather than text, and decoder, a GraphFst over those labels, is
    called on each of their lattices to map them back. It is one per Normalizer, not one per graph: build folds every
    graph against a single table (utils/far_compress.py).

    config is a TN config merged with configs/text_normalization/schema.py (cli.py does this). It reads:
        normalizer.tagger, normalizer.verbalizer, normalizer.post_processor, normalizer.spanner: the class (graph)
            and args of each graph
        normalizer.taggers, normalizer.verbalizers: the entries the tagger and verbalizer are built from; a verbalizer
            entry's layout, or else its class's layout attribute, limits the field orders tried for its class
        spanner: also build the span acceptor, from the tagger's grammars and into the tagger's .far
        final: the post-processor's language rules, if any; every post-processor also collapses runs of spaces
        lang: language of the Moses detokenizer and of sentence splitting
        cache_dir: dir of the .far caches, None for no cache
        tagger_far, verbalizer_far: .far names in cache_dir; the post-processor is cached in the verbalizer's
        overwrite_cache: rebuild every graph instead of restoring it
        compress: fold each graph's output labels (utils/far_compress.py), decoded after the shortest path
        max_number_of_permutations_per_split: the most field-order permutations a split of token groups may generate

    Args:
        config: a TN config (configs/text_normalization/<lang>.yaml), merged with the schema
    """

    # set by build when its graphs are folded; a subclass that does not run build keeps the pass-through
    decoder = Decoder()

    def __init__(self, config: DictConfig, runtime: str = None):
        self.decode = self.resolve_runtime(runtime or config.runtime)
        self.lang = config.lang
        self.build(config)
        self.generator = self.build_generator(
            config.normalizer.verbalizers, config.max_number_of_permutations_per_split
        )

    @cached_property
    def punct_processor(self) -> PunctProcessor:
        """Built on first use: every config has punctuation processing off, so most runs never need it."""
        return PunctProcessor(self.lang)

    def build(self, config: DictConfig):
        """
        Sets the verbalizer, tagger and post-processor (final's rules, if any, then the space collapse) on self, each
        the class and args of its normalizer entry, restored from its .far file in cache_dir or built from its config
        section's grammars. The grammars are instantiated once per section and only when the cache misses, so a hit
        compiles nothing and the spanner shares the tagger's classes. A
        cached graph is restored only if it was cached with the same compress setting (its .far holds a decode exactly
        when its graphs are folded). A built graph is optimized here, after the fold, so it is the same graph with and
        without a cache; a restored one is used as read. Each graph is then written to its .far by write_cache.

        With compress every graph is folded against one merged-label table, which self.decoder maps back to text
        (decode). The table is seeded from the decoders already in the .far files, so a graph rebuilt beside a
        restored one extends it rather than handing the same labels to different strings; decoders that disagree can
        only have been built apart, and then everything is rebuilt.
        """
        verbalizer_far, tagger_far = (
            os.path.join(config.cache_dir, far) if config.cache_dir else None
            for far in (config.verbalizer_far, config.tagger_far)
        )
        decoders = {far: restore_decoder(far) for far in dict.fromkeys([verbalizer_far, tagger_far]) if far}
        compressor = Compressor(*decoders.values()) if config.compress.tokenize else None
        if compressor is not None and compressor.conflict:
            logger.info(f"{config.cache_dir} holds decoders built apart, rebuilding every graph.")
        rebuild_all = config.overwrite_cache or (compressor is not None and compressor.conflict)
        stages = [
            ("verbalizer", "verbalizers", config.normalizer.verbalizers, verbalizer_far),
            ("tagger", "taggers", config.normalizer.taggers, tagger_far),
            ("post_processor", "final", {"final": config.final} if config.final else {}, verbalizer_far),
        ]
        if config.spanner:
            stages.insert(1, ("spanner", "taggers", config.normalizer.taggers, tagger_far))
        graphs, grammars = [], {}
        for name, section, fst_dict, far_file in stages:
            entry = config.normalizer[name]
            cls = get_class(entry.graph)
            key = entry.args["name"]
            cfg = with_data_hash(
                OmegaConf.to_container(fst_dict, resolve=True) if isinstance(fst_dict, DictConfig) else fst_dict
            )
            cached = None if rebuild_all else restore(far_file, key, cfg)
            if cached is not None and (decoders.get(far_file) is not None) != (compressor is not None):
                logger.info(f"{far_file} was cached with compress={compressor is None}, rebuilding {cls.__name__}.")
                cached = None
            router = {"router": True} if name == "tagger" and config.spanner else {}
            if cached is not None:
                graph = cls.load_cache(key, cached, **router)
            else:
                if section not in grammars:
                    grammars[section] = build_grammars(fst_dict)
                if router:
                    # the spanner, a stage earlier, read these classes unmarked; the routed tagger reads its marks, so
                    # each class the spanner marks is routed here, before the tagger unions them and before any fold
                    [
                        g.add_router(SPAN_CLASS_BYTES[i])
                        for i, (n, g) in enumerate(grammars[section].items())
                        if n not in self.spanner.RESERVED + ("word",)
                    ]
                    # word is what the spanner leaves unmarked, and the tagger's own passthrough now accepts it
                    grammars[section].pop("word", None)
                fuse = {}
                if name == "tagger" and config.fuse:
                    # fusing composes each class with its verbalizer grammar, which a verbalizer restored from the
                    # cache does not hold
                    if not self.verbalizer.fst_dict:
                        self.verbalizer.fst_dict = build_grammars(config.normalizer.verbalizers)
                    fuse = {"verbalizer": self.verbalizer}
                graph = cls(fst_dict=grammars[section], **entry.args, **router, **fuse)
                if compressor is not None:
                    graph.fst = compressor.fold(graph.fst)
                graph.fst.optimize()
            graphs += [(graph, far_file, cfg, cached is not None)]
            setattr(self, name, graph)
        self.decoder = (
            GraphFst.load_cache("decode", compressor.decoder().arcsort("ilabel").optimize())
            if compressor is not None
            else Decoder()
        )
        # the verbalizer and post-processor as one graph, so a line whose groups are all in orders the verbalizer reads
        # is verbalized and post-processed in one decode; the decoder in between turns folded labels back into the
        # text post reads. Kept beside them, and restored only when both of them were
        (_, _, vcfg, vrestored), (_, _, pcfg, prestored) = (
            next(g for g in graphs if g[0] is stage) for stage in (self.verbalizer, self.post_processor)
        )
        line_cfg = json.dumps([vcfg, pcfg])
        line = (
            restore(verbalizer_far, "verbalize_post", line_cfg)
            if vrestored and prestored and not rebuild_all
            else None
        )
        restored = line is not None
        if not restored:
            line = self.verbalizer.fst @ self.decoder.fst if self.decoder else self.verbalizer.fst
            line = (line @ self.post_processor.fst).optimize().arcsort("ilabel")
        # a PostProcessFst so it is called as post is, projected before the shortest path: over the transducer the
        # post grammars' quote-space ties break the other way (66 spaces before punctuation on 1000 en wiki lines)
        self.line = PostProcessFst.load_cache("verbalize_post", line)
        graphs += [(self.line, verbalizer_far, line_cfg, restored)]
        self.write_cache(graphs)
        if self.decode == self._normalize_kaldi:
            self.open_kaldi(graphs)

    def open_kaldi(self, graphs: list):
        """
        Opens each graph for the Kaldi decoder (utils/ntpk) from the .far that write_cache put it in; with no
        cache_dir the graphs go to a .far in a temporary directory kept for the Normalizer's life, since ntpk reads its
        graphs from a file and writes its lookahead tables beside it. ntpk maps folded output labels back to text
        itself, from the merged-label table handed to it as label -> bytes; with no fold the table is empty.
        """
        lib = ctypes.CDLL(os.path.join(os.path.dirname(__file__), "utils", "ntpk", "libtwopk.so"))
        lib.tp_tok.restype = lib.tp_open.restype = ctypes.c_void_p
        lib.tp_best.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "tok.tsv")
            with open(path, "w") as f:
                [
                    f.write(f"{label}\t{bs.hex()}\n")
                    for bs, label in (tok_from(self.decoder.fst) if self.decoder else {}).items()
                ]
            tok = lib.tp_tok(path.encode())
        unwritten = [(graph, cfg) for graph, far_file, cfg, _ in graphs if not far_file]
        if unwritten:
            self.kaldi_dir = tempfile.TemporaryDirectory()
            far = os.path.join(self.kaldi_dir.name, "kaldi.far")
            write_far(
                far, {g.name: g.fst.copy().arcsort("ilabel") for g, _ in unwritten}, {g.name: c for g, c in unwritten}
            )
            graphs = [(g, f or far, c, r) for g, f, c, r in graphs]
        handles = {
            graph.name: lib.tp_open(far_file.encode(), graph.name.encode(), NTPK_DEPTH, NTPK_K)
            for graph, far_file, _, _ in graphs
        }
        self.kaldi = lib, tok, handles, ctypes.create_string_buffer(1 << 20)

    def write_cache(self, graphs: list):
        """
        Writes graphs (from build) to their .far files, each .far once and only if one of its graphs was built, with
        the graphs restored from it. Each graph is stored under its name and its config in __config__. The decoder is
        one per .far and goes into every one written, not one per graph: a .far restored on its own has to carry the
        whole merged-label table, or the graphs rebuilt beside it next time would start the table over.
        """
        fars, configs, stale = {}, {}, set()
        for graph, far_file, cfg, restored in graphs:
            if not far_file:
                continue
            if not restored:
                stale.add(far_file)
            fars.setdefault(far_file, {})[graph.name] = graph.fst
            configs.setdefault(far_file, {})[graph.name] = cfg
        if self.decoder:
            [fars[far_file].update(decode=self.decoder.fst) for far_file in stale]
        [write_far(far_file, fars[far_file], configs[far_file]) for far_file in stale]

    def build_generator(self, verbalizers: DictConfig, max_number_of_permutations_per_split: int):
        """
        The permutation generator, splitting at max_number_of_permutations_per_split and limited, per entry of
        verbalizers, to the field orders its verbalizer accepts. The class's layout attribute is the ceiling: an
        entry's layout narrows it and never widens it, since an order the verbalizer does not accept can only be
        generated and then thrown away. A layout of None, from the class, means no ceiling: the generator permutes
        lazily over the fields the token carries, so a class that declares no layout gets every order rather than
        none. An entry whose orders are all outside its class's falls back to the class's, never to nothing.
        """
        layouts = {}
        for name, entry in verbalizers.items():
            ceiling = getattr(get_class(entry["graph"]), "layout", None) if "graph" in entry else None
            layout = entry.get("layout")
            if layout is None:
                layout = ceiling
            elif ceiling is not None:
                allowed = {tuple(f.split(":")[0] for f in order) for order in ceiling}
                capped = [order for order in layout if tuple(f.split(":")[0] for f in order) in allowed]
                if len(capped) != len(layout):
                    logger.info(
                        f"{name}: {len(layout) - len(capped)} of its layout's orders are not ones its "
                        f"verbalizer accepts, dropping them."
                    )
                layout = capped or ceiling
            if layout is not None:
                layouts[name] = build_trie(layout)
        return PermutationGenerator(layouts, max_number_of_permutations_per_split)

    def resolve_runtime(self, runtime: str):
        """The decode of runtime: _normalize_kaldi for kaldi, the pynini _normalize otherwise."""
        return self._normalize_kaldi if runtime == "kaldi" else self._normalize

    def __call__(self, graph: GraphFst, text) -> "pynini.FstLike":
        """
        The lattice of one graph over text, on the runtime chosen in __init__. Its output is the same either way,
        folded labels included, so decoder and the callers do not change with the runtime.
        """
        return self.decode(graph, text)

    def _normalize(self, graph: GraphFst, text) -> "pynini.FstLike":
        """The pynini shortest path over graph (GraphFst.__call__)."""
        return graph(text)

    def _normalize_kaldi(self, graph: GraphFst, text) -> "pynini.FstLike":
        """
        The Kaldi decode of graph's entry in its .far (utils/ntpk), as a one-path acceptor of the text it decodes to:
        ntpk has already mapped folded labels back, so the decoder passes the acceptor through unchanged. An empty Fst
        when there is no path, as the pynini lattice is.
        """
        lib, tok, handles, buf = self.kaldi
        b = text.encode("utf-8")
        m = lib.tp_best(handles[graph.name], tok, b, len(b), buf, len(buf))
        return pynini.accep(pynini.escape(ctypes.string_at(buf, m).decode("utf-8"))) if m >= 0 else pynini.Fst()

    def normalize_list(
        self,
        texts: List[str],
        punct_pre_process: bool = False,
        punct_post_process: bool = False,
        batch_size: int = 1,
        n_jobs: int = 1,
        **kwargs,
    ):
        """
        NeMo text normalizer

        Args:
            texts: list of input strings
            punct_pre_process: whether to do punctuation pre-processing
            punct_post_process: whether to do punctuation post-processing
            n_jobs: the maximum number of concurrently running jobs. If -1 all CPUs are used. If 1 is given,
                no parallel computing code is used at all, which is useful for debugging. For n_jobs below -1,
                (n_cpus + 1 + n_jobs) are used. Thus for n_jobs = -2, all CPUs but one are used.
            batch_size: Number of examples for each process
            **kwargs: passed to normalize

        Returns converted list input strings
        """

        def _process_batch(batch):
            return [
                self.normalize(
                    text,
                    punct_pre_process=punct_pre_process,
                    punct_post_process=punct_post_process,
                    **kwargs,
                )
                for text in tqdm(batch)
            ]

        batch = max(1, min(len(texts), batch_size))
        normalized_texts = Parallel(n_jobs=n_jobs)(
            delayed(_process_batch)(texts[i : i + batch]) for i in range(0, len(texts), batch)
        )
        return list(itertools.chain(*normalized_texts))

    def normalize(self, text: str, punct_pre_process: bool = False, punct_post_process: bool = False) -> str:
        """
        Main function. Normalizes tokens from written to spoken form
            e.g. 12 kg -> twelve kilograms

        Args:
            text: string that may include semiotic classes
            punct_pre_process: whether to perform punctuation pre-processing, for example, [25] -> [ 25 ]
            punct_post_process: whether to normalize punctuation

        Returns: spoken form
        """
        original_text = text
        if punct_pre_process:
            text = self.punct_processor.pre_process(text)
        if not (text := text.strip()):
            return text
        try:
            marked = self.decoder(self(self.spanner, text)).string() if self.tagger.router else text
            output = self.normalize_marked(marked)
        except Exception as e:
            logger.warning(f"Failed text: {text}: {e}")
            return text

        if punct_post_process:
            output = self.punct_processor(output, original_text, unescape=False)

        return output

    def normalize_marked(self, marked: str) -> str:
        """
        Spoken form of text the spanner has marked (or of raw text, with a tagger that is not routed): tagged, then
        verbalized and post-processed in one decode where every group is in an order the verbalizer reads.
        """
        lattice = self(self.tagger, marked)
        tagged_text = self.decoder(lattice).string()
        logger.debug(tagged_text)
        lattice = self(self.line, tagged_text)
        if lattice.num_states() != 0:
            return self.decoder(lattice).string()
        # a group in an order the verbalizer rejects: permute each split, then post-process the joined line
        output = []
        for permutations in self.generator(tagged_text):
            for permutation in permutations:
                lattice = self(self.verbalizer, permutation)
                if lattice.num_states() != 0:
                    break
            output.append(self.decoder(lattice).string())
        output = " ".join(output).strip()
        return self.decoder(self(self.post_processor, output)).string() if output else output

    def normalize_line(
        self,
        line: str,
        punct_pre_process=False,
        punct_post_process=True,
        text_field: str = "text",
        output_field: str = "normalized",
        **kwargs,
    ):
        """
        Normalizes "text_field" in line from a .json manifest

        Args:
            line: line of a .json manifest
            punct_pre_process: set to True to do punctuation pre-processing
            punct_post_process: set to True to do punctuation post-processing
            text_field: name of the field in the manifest to normalize
            output_field: name of the field in the manifest to save normalized text
            **kwargs: passed to normalize
        """
        line = orjson.loads(line)

        line[output_field] = self.normalize(
            text=line[text_field],
            punct_pre_process=punct_pre_process,
            punct_post_process=punct_post_process,
            **kwargs,
        )
        return line

    def normalize_manifest(
        self,
        manifest: str,
        n_jobs: int,
        punct_pre_process: bool,
        punct_post_process: bool,
        batch_size: int,
        output_filename: Optional[str] = None,
        text_field: str = "text",
        output_field: str = "normalized",
        **kwargs,
    ):
        """
        Normalizes "text_field" from .json manifest.

        Args:
            manifest: path to .json manifest file
            n_jobs: the maximum number of concurrently running jobs. If -1 all CPUs are used. If 1 is given,
                no parallel computing code is used at all, which is useful for debugging. For n_jobs below -1,
                (n_cpus + 1 + n_jobs) are used. Thus for n_jobs = -2, all CPUs but one are used.
            punct_pre_process: set to True to do punctuation pre-processing
            punct_post_process: set to True to do punctuation post-processing
            batch_size: number of samples to process per iteration (int)
            output_filename: path to .json file to save normalized text
            text_field: name of the field in the manifest to normalize
            output_field: name of the field in the manifest to save normalized text
            **kwargs: extra args for audio-based normalization, passed to normalize
        """

        def _process_batch(batch):
            return [
                self.normalize_line(
                    line=line,
                    punct_pre_process=punct_pre_process,
                    punct_post_process=punct_post_process,
                    text_field=text_field,
                    output_field=output_field,
                    **kwargs,
                )
                for line in tqdm(batch)
            ]

        if output_filename is None:
            output_filename = str(Path(manifest).with_name(f"{Path(manifest).stem}_normalized{Path(manifest).suffix}"))

        with open(manifest, 'r') as f:
            lines = f.readlines()

        logger.warning(f'Normalizing {len(lines)} line(s) of {manifest}...')

        batch = max(1, min(len(lines), batch_size))
        normalized_lines = Parallel(n_jobs=n_jobs)(
            delayed(_process_batch)(lines[i : i + batch]) for i in range(0, len(lines), batch)
        )

        with open(output_filename, "wb") as f_out:
            for line in itertools.chain(*normalized_lines):
                if isinstance(line[output_field], set):
                    if len(line[output_field]) > 1:
                        logger.warning("Len of " + str(line[output_field]) + " > 1 ")
                    line[output_field] = line[output_field].pop()
                f_out.write(orjson.dumps(line, option=orjson.OPT_APPEND_NEWLINE))

        logger.warning(f'Normalized version saved at {output_filename}')

    def split_text_into_sentences(self, text: str, additional_split_symbols: str = "") -> List[str]:
        r"""
        Split text into sentences.

        Args:
            text: text
            additional_split_symbols: Symbols to split sentences if eos sentence split resulted in a long sequence.
                Use '|' as a separator between symbols, for example: ';|:'. Use '\s' to split by space.

        Returns list of sentences
        """
        lower_case_unicode, upper_case_unicode = ("\u0430-\u04ff", "\u0410-\u042f") if self.lang == "ru" else ("", "")

        # end of quoted speech - to be able to split sentences by full stop
        text = re.sub(r"([\.\?\!])([\"\'])", r"\g<2>\g<1> ", text)
        # remove extra space
        text = re.sub(r" +", " ", text)

        # remove space in the middle of the lower case abbreviation to avoid splitting into separate sentences
        matches = re.findall(rf"[a-z{lower_case_unicode}]\.\s[a-z{lower_case_unicode}]\.", text)
        for match in matches:
            text = text.replace(match, match.replace(". ", "."))

        # Read and split transcript by utterance (roughly, sentences)
        split_pattern = rf"(?<!\w\.\w.)(?<![A-Z{upper_case_unicode}][a-z{lower_case_unicode}]+\.)(?<![A-Z{upper_case_unicode}]\.)(?<=\.|\?|\!|\.”|\?”\!”)\s(?![0-9]+[a-z]*\.)"
        sentences = regex.split(split_pattern, text)
        return additional_split(sentences, additional_split_symbols)
