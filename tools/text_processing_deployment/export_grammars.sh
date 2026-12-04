#!/bin/bash

# Copyright (c) 2021, NVIDIA CORPORATION.  All rights reserved.
# Copyright 2015 and onwards Google, Inc.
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

# This script compiles and exports WFST-grammars from nemo_text_processing, builds C++ production backend Sparrowhawk (https://github.com/google/sparrowhawk) in docker,
# plugs grammars into Sparrowhawk and returns prompt inside docker.
# For inverse text normalization run:
#       bash export_grammars.sh --GRAMMARS=itn_grammars --LANGUAGE=en
#       echo "two dollars fifty" | ../../src/bin/normalizer_main --config=sparrowhawk_configuration.ascii_proto
# For text normalization run:
#       bash export_grammars.sh --GRAMMARS=tn_grammars --LANGUAGE=en
#       echo "\$2.5" | ../../src/bin/normalizer_main --config=sparrowhawk_configuration.ascii_proto
#
# To test TN grammars, run:
#       bash export_grammars.sh --GRAMMARS=tn_grammars --LANGUAGE=en --MODE=test
#
# To test ITN grammars, run:
#       bash export_grammars.sh --GRAMMARS=itn_grammars --LANGUAGE=en --MODE=test

GRAMMARS="itn_grammars" # tn_grammars
INPUT_CASE="lower_cased" # cased
LANGUAGE="en" # language; list available ones with: ls ../../nemo_text_processing/{text_normalization,inverse_text_normalization}/*/taggers/tokenize_and_classify.py | cut -d/ -f4,5
MODE="export" # default is one of {'export', 'interactive', 'test', 'ci'}. Default "export"
OVERWRITE_CACHE="True" # Set to False to re-use .far files
FORCE_REBUILD="False" # Set to True to re-build docker file
WHITELIST="" # Path to a whitelist file, if None the default will be used
FAR_PATH=$(pwd) # Path where the grammars should be written

for ARG in "$@"
do
    key=$(echo $ARG | cut -f1 -d=)
    value=$(echo $ARG | cut -f2 -d=)

    if [[ $key == *"--"* ]]; then
        v="${key/--/}"
        declare $v="${value}"
    fi
done

case ${GRAMMARS} in
  tn_grammars) KIND=text_normalization ;;
  itn_grammars) KIND=inverse_text_normalization ;;
  *) echo "[E] GRAMMARS must be tn_grammars or itn_grammars, got '${GRAMMARS}'"; exit 1 ;;
esac
GRAMMAR_ROOT="$(dirname "$0")/../../nemo_text_processing/${KIND}"
if [[ ! -f ${GRAMMAR_ROOT}/${LANGUAGE}/taggers/tokenize_and_classify.py ]]; then
  echo "[E] No ${GRAMMARS} for LANGUAGE=${LANGUAGE}. Available: $(ls ${GRAMMAR_ROOT}/*/taggers/tokenize_and_classify.py | awk -F/ '{print $(NF-2)}' | tr '\n' ' ')"
  exit 1
fi

CACHE_DIR=${FAR_PATH}/${LANGUAGE}_${GRAMMARS}_${INPUT_CASE}

echo "GRAMMARS = $GRAMMARS"
echo "MODE = $MODE"
echo "LANGUAGE = $LANGUAGE"
echo "INPUT_CASE = $INPUT_CASE"
echo "CACHE_DIR = $CACHE_DIR"
echo "OVERWRITE_CACHE = $OVERWRITE_CACHE"
echo "FORCE_REBUILD = $FORCE_REBUILD"
echo "WHITELIST = $WHITELIST"

# check if WHITELIST file exists
if [[ ${WHITELIST} != "" ]] && [[ -f $WHITELIST ]]; then
  WHITELIST="--whitelist=${WHITELIST} "
  echo "[I] Whitelist file wasn't provided or doesn't exist, using default"
else
  WHITELIST=""
fi


if [[ ${OVERWRITE_CACHE,,} == "true" ]] ; then
  OVERWRITE_CACHE="--overwrite_cache "
else
  OVERWRITE_CACHE=""
fi

CLASSIFY_FAR=${CACHE_DIR}"/classify/tokenize_and_classify.far"
VERBALIZE_FAR=${CACHE_DIR}"/verbalize/verbalize.far"

# check if .far files do not exist
if [[ ! -f $CLASSIFY_FAR ]] || [[ ! -f $VERBALIZE_FAR ]] ; then
  echo "[I] FSTs do not exist, will overwrite cache"
  OVERWRITE_CACHE="--overwrite_cache "
fi

if [[ ${OVERWRITE_CACHE} != "" ]] ; then
  echo "[I] Exporting grammars"
  python3 pynini_export.py --output_dir=${FAR_PATH} --grammars=${GRAMMARS} --input_case=${INPUT_CASE} \
    --language=${LANGUAGE} --cache_dir=${CACHE_DIR} ${WHITELIST} ${OVERWRITE_CACHE} || exit 1
fi

if [[ ${FORCE_REBUILD,,} == "true" ]]; then
  FORCE_REBUILD="--no-cache"
  else FORCE_REBUILD=""
fi

find . -name "Makefile" -type f -delete

if [[ ${MODE} == "test" ]] || [[ ${MODE} == "interactive" ]]; then
  MODE=${MODE}_${GRAMMARS}
  bash docker/build.sh $FORCE_REBUILD
  bash docker/launch.sh $MODE $LANGUAGE $INPUT_CASE $GRAMMARS $FAR_PATH
else
  echo "done mode: $MODE"
  exit 0
fi