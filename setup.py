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

import glob
import os

import pynini
from Cython.Build import cythonize
from setuptools import Extension, setup

# fastarc calls into the OpenFst inside pynini's wheel, so it links the wheel's own libfst and needs the matching
# OpenFst headers (pynini 2.1.7 = OpenFst 1.8.4), which the wheel does not ship: point OPENFST_INCLUDE at them
libs = os.path.join(os.path.dirname(os.path.dirname(pynini.__file__)), "pynini.libs")
fst_libs = [glob.glob(os.path.join(libs, f"{name}-*.so*"))[0] for name in ("libfstscript", "libfst")]

setup(
    ext_modules=cythonize(
        [
            Extension(
                f"nemo_text_processing.text_normalization.utils.{name}",
                [f"nemo_text_processing/text_normalization/utils/{name}.pyx"],
                language="c++",
                include_dirs=[os.environ["OPENFST_INCLUDE"]],
                extra_compile_args=["-std=c++17", "-O3"],
                extra_objects=fst_libs,
                extra_link_args=[f"-Wl,-rpath,$ORIGIN/../../../pynini.libs:{libs}"],
            )
            for name in ("fastarc", "fastperm", "viterbi")
        ],
        include_path=["third_party/pywrapfst"],
    )
)
