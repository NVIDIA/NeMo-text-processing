#! /bin/bash
# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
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

# Runs a language's test case files through Sparrowhawk, one shunit2 test per file:
#     bash test_sparrowhawk.sh <grammars dir> <language test dir> tn|itn [cased]
# Each <lang>/test_sparrowhawk_{normalization,inverse_text_normalization,inverse_text_normalization_cased}.sh is a
# symlink to this script, which takes the mode from that name and the language from the symlink's folder, so
#     cd <lang> && bash test_sparrowhawk_normalization.sh [<grammars dir>] [<language test dir>]
# TN reads data_text_normalization/test_cases_*.txt, ITN reads data_inverse_text_normalization/test_cases_*.txt, and
# only cased ITN grammars get the *_cased.txt files.
# Lines are input~expected[~alternative...]; a case passes if the output matches any expected column.
# A language needing another Sparrowhawk config replaces its symlink with a script that sets CONFIG and sources this one.
# Files or cases Sparrowhawk can't pass are skipped via the language's .pytest, as whole files or file:case-number:
#     [sparrowhawk]
#     pleasefixme = data_text_normalization/test_cases_roman.txt data_text_normalization/test_cases_money.txt:51

NAME=$(basename "$0" .sh)
GRAMMARS_DIR=${1:-/workspace/sparrowhawk/documentation/grammars}
TEST_DIR=${2:-$(cd "$(dirname "$0")" && pwd)}
MODE=${3:-$([[ $NAME == *inverse* ]] && echo itn || echo tn)}
CASED=${4:-$([[ $NAME == *_cased ]] && echo cased)}
CONFIG=${CONFIG:-sparrowhawk_configuration.ascii_proto}

clean() {
  sed -e 's/\xC2\xA0/ /g' -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//'
}

pleasefixme() {
  awk '/^\[/ { s = ($0 == "[sparrowhawk]") }
       s && /^pleasefixme[[:space:]]*=/ { sub(/^[^=]*=/, ""); p = 1; print; next }
       s && p && /^[[:space:]]/ { print; next }
       { p = 0 }' "$1/.pytest" | tr -s '[:space:]' '\n'
}

runtest() {
  base=$(basename "$(dirname "$1")")/$(basename "$1")
  cd "$GRAMMARS_DIR"
  n=0
  while IFS= read -r testcase || [ -n "$testcase" ]; do
    n=$((n + 1))
    if grep -qx "$base:$n" <<< "$PLEASEFIXME"; then
      echo "pleasefixme: $base:$n"
      continue
    fi
    IFS='~' read -r -a columns <<< "$testcase"
    pred=$(printf '%s\n' "${columns[0]}" | sed 's/\\/\\\\/g' | normalizer_main --config="$CONFIG" 2>&1 | tail -n 1 | clean)
    match=$(echo "${columns[1]}" | clean)
    for expected in "${columns[@]:2}"; do
      [ "$(echo "$expected" | clean)" = "$pred" ] && match=$pred
    done
    assertEquals "${columns[0]}" "$match" "$pred"
  done < "$1"
}

suite() {
  dir=$TEST_DIR/data_text_normalization
  [ "$MODE" = itn ] && dir=$TEST_DIR/data_inverse_text_normalization
  PLEASEFIXME=$(pleasefixme "$TEST_DIR")
  for file in "$dir"/test_cases_*.txt; do
    [[ $file == *normalize_with_audio* ]] && continue
    if grep -qx "$(basename "$dir")/$(basename "$file")" <<< "$PLEASEFIXME"; then
      echo "pleasefixme: $(basename "$dir")/$(basename "$file")"
      continue
    fi
    [[ $MODE == itn && -z $CASED && $file == *_cased.txt ]] && continue
    name=${file##*/test_cases_}
    name=test_${name%.txt}
    eval "$name() { runtest '$file'; }"
    suite_addTest "$name"
  done
}

shift $#
. /workspace/shunit2/shunit2
