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

"""
Text normalization from the command line. --lang (or lang=) names the config in configs/text_normalization (default
en), the words that are not a flag or a key=value override are the text, and every config key can be overridden, e.g.:
    python cli.py --lang=en It cost $20 on Jan. 5, 2021 cache_dir=/path/cache
    python cli.py input_file=/path/sentences.txt output_file=/path/normalized.txt
    python cli.py --lang=en_with_audio input_file=/path/manifest.json output_file=/path/out.json n_tagged=30
input_file, when set, is normalized instead of the text.

A config with an audio section (e.g. en_with_audio) builds a NormalizerWithAudio, which provides multiple
normalization options and chooses the one that minimizes CER against the ASR output. Its input is a .json manifest
whose lines have the manifest_text_field ("text") and manifest_asr_pred_field ("pred_text", see
https://github.com/NVIDIA/NeMo/blob/main/examples/asr/transcribe_speech.py on how to transcribe a manifest), e.g.:
    {"text": "In December 2015, ...", "pred_text": "on december two thousand fifteen"}
or text, to see the normalization options without audio.

Set cache_dir to build the .far grammars once and reuse them.
"""

import codecs
import os
import re
import sys
from time import perf_counter

import hydra
import pynini
from omegaconf import DictConfig, OmegaConf, open_dict

from nemo_text_processing import logger
from nemo_text_processing.configs.text_normalization.schema import Config
from nemo_text_processing.text_normalization.base.graph_utils import SPAN_CLASS_BYTES, SPAN_CLOSE, SPAN_OPEN
from nemo_text_processing.text_normalization.normalize import Normalizer
from nemo_text_processing.text_normalization.normalize_with_audio import NormalizerWithAudio
from nemo_text_processing.text_normalization.utils.data_loader_utils import load_file, write_file
from nemo_text_processing.text_normalization.utils.far_compress import tok_from


def hydra_runner(
    # absolute: run as an installed entry point, hydra reads a relative config_path as a python package
    config_path: str = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "configs", "text_normalization"
    ),
    config_name: str = "en",
):
    """hydra.main over the TN configs, where lang=<x> on the command line also selects <x>.yaml unless --config-name is given."""

    def decorator(fn):
        def wrapper():
            args = sys.argv[1:]
            if not any(a.startswith(("--config-name", "-cn")) for a in args):
                lang = next((a.split("=", 1)[1] for a in args if a.startswith("lang=")), None)
                if lang:
                    sys.argv.insert(1, f"--config-name={lang}")
            return hydra.main(version_base="1.3", config_path=config_path, config_name=config_name)(fn)()

        return wrapper

    return decorator


@hydra_runner()
def main(config: DictConfig):
    config = OmegaConf.merge(OmegaConf.structured(Config), config)
    # a config without a normalizer section (the audio configs) takes its language's
    if not config.normalizer.taggers:
        loaded = OmegaConf.load(
            os.path.join(os.path.dirname(__file__), "..", "..", "configs", "text_normalization", f"{config.lang}.yaml")
        )
        loaded.merge_with({k: config[k] for k in config if k not in ("normalizer", "audio", "final")})
        with open_dict(config):
            config.normalizer = OmegaConf.to_container(loaded.normalizer, resolve=True)
    kwargs = {}
    if "audio" in config and not config.stream:
        if not (config.input_file or "").endswith(".json") and (config.input_file or config.text is None):
            raise ValueError(
                "Provide either path to .json manifest with 'input_file' OR "
                + "an input text with 'text' (for debugging without audio)"
            )
        normalizer = NormalizerWithAudio(config)
        kwargs = {
            "n_tagged": config.n_tagged,
            "asr_pred_field": config.manifest_asr_pred_field,
            "cer_threshold": config.cer_threshold,
        }
    else:
        normalizer = Normalizer(config)
    if config.stream:
        if not config.spanner:
            raise ValueError("--stream reads through the spanner: set spanner=true")
        return repl(normalizer)
    start_time = perf_counter()
    if not config.input_file:
        output = normalizer.normalize(
            config.text,
            punct_pre_process=config.punct_pre_process,
            punct_post_process=config.punct_post_process,
            **kwargs,
        )
        print("=" * 40)
        print(output)
        print("=" * 40)
    elif config.input_file.endswith(".json"):
        normalizer.normalize_manifest(
            config.input_file,
            n_jobs=config.n_jobs,
            punct_pre_process=config.punct_pre_process,
            punct_post_process=config.punct_post_process,
            batch_size=config.batch_size,
            text_field=config.manifest_text_field,
            output_field=config.output_field,
            output_filename=config.output_file,
            **kwargs,
        )
    else:
        logger.info("Loading data: " + config.input_file)
        data = load_file(config.input_file)

        logger.info("- Data: " + str(len(data)) + " sentences")
        normalizer_prediction = normalizer.normalize_list(
            data,
            punct_pre_process=config.punct_pre_process,
            punct_post_process=config.punct_post_process,
        )
        if config.output_file:
            write_file(config.output_file, normalizer_prediction)
            logger.info(f"- Normalized. Writing out to {config.output_file}")
        else:
            logger.info(normalizer_prediction)

    logger.info(f"Execution time: {perf_counter() - start_time:.02f} sec")


# hydra flags whose value may be the next argument
HYDRA_FLAGS_WITH_VALUE = {
    "--config-path",
    "-cp",
    "--config-name",
    "-cn",
    "--config-dir",
    "-cd",
    "--cfg",
    "-c",
    "--package",
    "-p",
}


OPEN, CLOSE = SPAN_OPEN.encode(), SPAN_CLOSE.encode()
SPAN = re.compile(OPEN + b"[" + re.escape(bytes(SPAN_CLASS_BYTES)) + b"].*?" + CLOSE, re.S)


class Trie:
    """Interned output prefixes: a node is (parent, label), so the common prefix of two paths is a walk up."""

    def __init__(self):
        self.par, self.dep, self.node = [(-1, 0)], [0], {}

    def push(self, n: int, label: int) -> int:
        if not label:
            return n
        k = (n, label)
        m = self.node.get(k)
        if m is None:
            m = self.node[k] = len(self.par)
            self.par.append(k)
            self.dep.append(self.dep[n] + 1)
        return m

    def common(self, a: int, b: int) -> int:
        par, dep = self.par, self.dep
        while dep[a] > dep[b]:
            a = par[a][0]
        while dep[b] > dep[a]:
            b = par[b][0]
        while a != b:
            a, b = par[a][0], par[b][0]
        return a

    def labels(self, n: int, upto: int = 0) -> list:
        """The labels on the path to n below depth upto, in order."""
        out = []
        while self.dep[n] > upto:
            n, label = self.par[n]
            out.append(label)
        return out[::-1]


class Frontier:
    """
    The spanner indexed for a per-byte Viterbi walk: a column is state -> (best cost, trie node), the node being
    that path's own output, never a common prefix of two paths -- extending a common prefix welds one reading's
    start to another's continuation and invents output no reading has.

    Args:
        fst: the spanner
        table: merged label -> its bytes, for a folded spanner; empty otherwise
    """

    def __init__(self, fst: "pynini.Fst", table: dict):
        zero = pynini.Weight.zero(fst.weight_type())
        self.start, self.table, self.cache = fst.start(), table, {}
        self.byte, self.eps, self.final = {}, {}, {}
        for q in fst.states():
            for a in fst.arcs(q):
                key = q if a.ilabel == 0 else (q, a.ilabel)
                (self.eps if a.ilabel == 0 else self.byte).setdefault(key, []).append(
                    (a.olabel, float(a.weight), a.nextstate)
                )
            if fst.final(q) != zero:
                self.final[q] = float(fst.final(q))

    def decode(self, label: int) -> bytes:
        return self.table[label] if label > 255 else bytes([label])

    def trans(self, q: int, b: int) -> tuple:
        """
        Everything reachable from q by reading b, the input-epsilon closure folded in, as (labels, cost, target),
        built on first use. Closing before the byte is known would expand every mark-insertion chain q can start,
        most of which die on the next byte; closing through to it keeps only the branches that can read it.
        """
        out = self.cache.get((q, b))
        if out is not None:
            return out
        out, seen, stack = [], {(q, ()): 0.0}, [(q, (), 0.0)]
        while stack:
            s, em, c = stack.pop()
            for label, w, dst in self.byte.get((s, b), ()):
                out.append((em + (label,) if label else em, c + w, dst))
            for label, w, dst in self.eps.get(s, ()):
                nem, nc = (em + (label,) if label else em), c + w
                if seen.get((dst, nem), float("inf")) > nc:
                    seen[(dst, nem)] = nc
                    stack.append((dst, nem, nc))
        self.cache[(q, b)] = out = tuple(out)
        return out

    def step(self, col: dict, trie: Trie, b: int) -> dict:
        nxt = {}
        for q, (c, n) in col.items():
            for em, w, dst in self.trans(q, b):
                node, cost = n, c + w
                for label in em:
                    node = trie.push(node, label)
                hit = nxt.get(dst)
                if hit is None or cost < hit[0] - 1e-9:
                    nxt[dst] = (cost, node)
        return nxt

    def close(self, col: dict, trie: Trie) -> dict:
        """
        col closed over input-epsilon arcs. Folded transitions only emit a chain when a byte follows it, and a
        span's closing mark is an insertion, so at the end of the input the column is closed once here.
        """
        col, stack = dict(col), list(col)
        while stack:
            q = stack.pop()
            c, n = col[q]
            for label, w, dst in self.eps.get(q, ()):
                hit = col.get(dst)
                if hit is None or c + w < hit[0] - 1e-9:
                    col[dst] = (c + w, trie.push(n, label))
                    stack.append(dst)
        return col


class Stream:
    """
    One input stream through a Normalizer's spanner, by prefix agreement: the spanner's Viterbi column is advanced
    a byte at a time and the output every surviving path agrees on is released as soon as it is agreed -- plain text
    as it stands, each span through the normalizer once its closing mark is agreed, an open span held at its opening
    mark since its class and extent settle together. push takes text as it arrives and returns what it settles;
    finish ends the input and returns the rest.

    Args:
        normalizer: a Normalizer built with spanner
        frontier: its spanner, indexed (Frontier), shared by every stream
    """

    def __init__(self, normalizer, frontier: Frontier):
        self.normalizer, self.frontier = normalizer, frontier
        self.reset()

    def reset(self):
        # emitted counts labels released, consumed the input bytes they cover (the spanner copies input, inserting
        # only its marks)
        self.trie, self.col, self.emitted, self.consumed = Trie(), {self.frontier.start: (0.0, 0)}, 0, 0

    def push(self, text: str) -> str:
        out = []
        for b in text.encode("utf-8"):
            col = self.frontier.step(self.col, self.trie, b)
            if not col:
                continue
            self.col = col
            nodes = iter(col.values())
            n = next(nodes)[1]
            for _, m in nodes:
                n = self.trie.common(n, m)
            out.append(self.release(self.trie.labels(n, self.emitted), hold=True))
        return "".join(out)

    def finish(self) -> str:
        """The best complete path's unreleased output, then the stream starts over."""
        col = self.frontier.close(self.col, self.trie)
        done = [(c + self.frontier.final[q], n) for q, (c, n) in col.items() if q in self.frontier.final]
        out = self.release(self.trie.labels(min(done)[1], self.emitted), hold=False) if done else ""
        self.reset()
        return out

    def release(self, labels: list, hold: bool) -> str:
        """
        The agreed labels past what is already out, rendered: up to an unclosed span's opening mark when hold, and
        never through a merged label or a UTF-8 sequence, both of which go out whole.
        """
        tail = b"".join(map(self.frontier.decode, labels))
        cut = len(tail)
        if hold and tail.rfind(OPEN) > tail.rfind(CLOSE):
            cut = tail.rfind(OPEN)
        while 0 < cut < len(tail) and 0x80 <= tail[cut] < 0xC0:
            cut -= 1
        k, size = 0, 0
        while k < len(labels) and size + len(self.frontier.decode(labels[k])) <= cut:
            size += len(self.frontier.decode(labels[k]))
            k += 1
        if not k:
            return ""
        self.emitted += k
        self.consumed += size - 2 * tail[:size].count(OPEN) - tail[:size].count(CLOSE)
        return self.render(tail[:size])

    def render(self, chunk: bytes) -> str:
        """Plain text as it stands; each span through the normalizer, or its own text if that finds no path."""
        out, i = [], 0
        for m in SPAN.finditer(chunk):
            out.append(chunk[i : m.start()].decode("utf-8"))
            i = m.end()
            if m.end() - m.start() == 3:
                # a span over no input: the date class matches the empty string, and closing a column with nothing
                # read can end on it
                continue
            span = m.group(0).decode("utf-8")
            try:
                out.append(self.normalizer.normalize_marked(span))
            except Exception:
                out.append(span[2:-1])
        out.append(chunk[i:].decode("utf-8"))
        return "".join(out)


def repl(normalizer: Normalizer):
    """
    --stream. On a terminal, normalizes typing as it arrives: each keystroke goes into the stream, and the line shows
    what is settled, normalized, then dimmed the typed text still being read, then the stream's numbers for that key
    -- push time, bytes typed but not yet released, live spanner states, transitions built. Enter ends the line and
    prints its totals; backspace edits it; Ctrl-D on an empty line or Ctrl-C quits. Piped input is streamed instead,
    each released piece printed as it comes and the totals written to stderr at the end.
    """
    fd = sys.stdin.fileno()
    decode = codecs.getincrementaldecoder("utf-8")()
    table = {label: bs for bs, label in tok_from(normalizer.decoder.fst).items()} if normalizer.decoder else {}
    frontier = Frontier(normalizer.spanner.fst, table)
    stream = Stream(normalizer, frontier)
    times, lags = [], []

    def push(text):
        t = perf_counter()
        out = stream.push(text)
        times.append(1000 * (perf_counter() - t))
        lags.append(len(line.encode()) - stream.consumed)
        return out

    def totals():
        if not times:
            return "no input"
        return (
            f"{len(times)} pushes, {sum(times) / len(times):.3f} ms mean, {max(times):.3f} ms max push; "
            f"lag {sum(lags) / len(lags):.1f} B mean, {max(lags)} B max; {len(stream.frontier.cache)} transitions built"
        )

    if not os.isatty(fd):
        t0, nbytes, line = perf_counter(), 0, ""
        while chunk := sys.stdin.buffer.read1(4096):
            nbytes += len(chunk)
            for part in re.split("(\n)", decode.decode(chunk)):
                if part == "\n":
                    print(stream.finish() + "\n", end="", flush=True)
                    line = ""
                else:
                    line += part
                    print(push(part), end="", flush=True)
        print(stream.finish(), flush=True)
        wall = perf_counter() - t0
        print(f"{nbytes} bytes in {wall:.3f} s ({nbytes / wall:,.0f} B/s); {totals()}", file=sys.stderr)
        return
    import shutil
    import termios
    import tty

    def emit(text):
        # released text is final: written once, never redrawn. pos counts what is on screen of the current line,
        # prompt included, live region excluded; end, the live region included
        nonlocal pos, end
        sys.stdout.write(text)
        pos = end = pos + len(text)

    def erase():
        # back to the live region's start and clear from there. A line that ends exactly at the margin leaves the
        # cursor on that row until the next character, so the cursor's row is (n - 1) // width, not n // width;
        # counting it as n // width walks one row too far up at every such keystroke
        w = shutil.get_terminal_size().columns
        row = (end - 1) // w if end else 0
        target_row, target_col = divmod(pos, w)
        move = (
            "\r\n" * (target_row - row)
            if target_row > row
            else (f"\x1b[{row - target_row}A" if row > target_row else "")
        )
        sys.stdout.write(move + "\r" + (f"\x1b[{target_col}C" if target_col else "") + "\x1b[J")

    def draw():
        nonlocal end
        pending = line.encode()[stream.consumed :].decode("utf-8", "ignore")
        stats = (
            f"  {times[-1]:.3f} ms  {lags[-1]} B pending  {len(stream.col)} states  {len(stream.frontier.cache)} cached"
            if times
            else ""
        )
        sys.stdout.write(f"\x1b[2m{pending}\x1b[0m\x1b[2;36m{stats}\x1b[0m")
        end = pos + len(pending) + len(stats)
        sys.stdout.flush()

    print("streaming normalization: type, Enter ends a line, Ctrl-D on an empty line quits", file=sys.stderr)
    old = termios.tcgetattr(fd)
    tty.setcbreak(fd)
    line, printed, acc, pos, end = "", "", "", 0, 0
    try:
        emit("> ")
        draw()
        while True:
            data = os.read(fd, 64)
            if data.startswith(b"\x1b"):
                continue
            for ch in decode.decode(data):
                if ch == "\x04" and not line:
                    return
                erase()
                if ch in "\r\n":
                    acc += stream.finish()
                    emit(acc[len(printed) :])
                    sys.stdout.write(f"\n\x1b[2;36m  {totals()}\x1b[0m\n")
                    line, printed, acc, pos, end = "", "", "", 0, 0
                    times.clear(), lags.clear()
                    emit("> ")
                elif ch in "\x7f\x08":
                    # only the text not yet released can be taken back; a fresh stream re-reads the shorter line,
                    # and what it releases again is not printed twice
                    if line.encode()[stream.consumed :]:
                        line, stream = line[:-1], Stream(normalizer, frontier)
                        acc = push(line)
                elif ch.isprintable():
                    line += ch
                    acc += push(ch)
                if len(acc) > len(printed):
                    emit(acc[len(printed) :])
                    printed = acc
                draw()
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        print()


def cli():
    """
    Runs main with sys.argv rewritten for hydra: --lang=<lang>, --lang <lang> and lang=<lang> become
    --config-name=<lang>, and the words that are neither a flag, a flag's value nor a key=value override are joined
    into the text override.
    """
    argv, words = [sys.argv[0]], []
    args = iter(sys.argv[1:])
    for arg in args:
        if arg == "--lang":
            argv.append(f"--config-name={next(args)}")
        elif arg.startswith("--lang=") or arg.startswith("lang="):
            argv.append("--config-name=" + arg.split("=", 1)[1])
        elif arg == "--stream":
            # ++: the language configs do not carry the key, which hydra composes before the schema merge adds it
            argv.append("++stream=true")
        elif arg in HYDRA_FLAGS_WITH_VALUE:
            argv += [arg, next(args)]
        elif (arg.startswith("-") and not arg[1:2].isdigit()) or "=" in arg:
            argv.append(arg)
        else:
            words.append(arg)
    if words:
        text = " ".join(words).replace("\\", "\\\\").replace("'", "\\'")
        argv.append(f"text='{text}'")
    sys.argv = argv
    main()


def inverse_cli():
    """
    cli with the configs read from configs/inverse_text_normalization. --config-path, not --config-dir: a
    --config-dir is searched after the primary path, so a TN config of the same name would win.
    """
    sys.argv.insert(
        1,
        "--config-path="
        + os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "..", "configs", "inverse_text_normalization"
        ),
    )
    cli()


if __name__ == "__main__":
    cli()
