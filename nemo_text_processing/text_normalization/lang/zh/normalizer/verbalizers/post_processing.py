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


import pynini
from pynini.lib import pynutil, utf8

from nemo_text_processing.text_normalization.base.graph_utils import (
    NEMO_ALPHA,
    NEMO_DIGIT_ARABIC,
    NEMO_NOT_SPACE,
    NEMO_PUNCT,
    NEMO_SIGMA,
    NEMO_WHITE_SPACE,
    TokenFst,
    get_abs_path,
)
from nemo_text_processing.text_normalization.base.verbalizers.postprocess import (
    PostProcessingFst as BasePostProcessingFst,
)

# Tokens are joined with spaces in verbalization; Chinese output has none between non-space characters.
POST_PROCESS = [
    (pynini.closure(NEMO_WHITE_SPACE), "", NEMO_NOT_SPACE, NEMO_NOT_SPACE),
]


class PostProcessingFst(BasePostProcessingFst):
    """
    Finite state transducer that post-processes an entire sentence after verbalization is complete: the rules of
    POST_PROCESS above.

    Args:
        weight: weight of the grammar in the post-processor's union
    """

    def __init__(self, weight: float = 0):
        super().__init__(rules=POST_PROCESS, weight=weight)


# TODO: nothing builds this since the generic verbalizer replaced zh's verbalize_final (which applied it with every
# option off, an identity). Integrate it as an option of the config's verbalizers.final, or fold it into PostProcessingFst.
class PostProcessor(TokenFst):
    '''
    Postprocessing of TN, now contains:
        1. punctuation removal
        2. letter case conversion
        3. oov tagger
    '''

    fields = set()

    def __init__(
        self,
        remove_puncts: bool = False,
        to_upper: bool = False,
        to_lower: bool = False,
        tag_oov: bool = False,
        deterministic: bool = True,
        weight: float = 0,
    ):
        super().__init__(name="PostProcessor", deterministic=deterministic, weight=weight)

        graph = pynini.cdrewrite('', '', '', NEMO_SIGMA)
        if remove_puncts:
            remove_puncts_graph = pynutil.delete(
                pynini.union(
                    NEMO_PUNCT,
                    pynini.string_file(
                        get_abs_path(
                            "nemo_text_processing.text_normalization.lang.zh.normalizer",
                            'data/char/punctuations_zh.tsv',
                        )
                    ),
                )
            )
            graph @= pynini.cdrewrite(remove_puncts_graph, "", "", NEMO_SIGMA).optimize()

        if to_upper or to_lower:
            if to_upper:
                conv_cases_graph = pynini.inverse(
                    pynini.string_file(
                        get_abs_path(
                            "nemo_text_processing.text_normalization.lang.zh.normalizer",
                            'data/char/upper_to_lower.tsv',
                        )
                    )
                )
            else:
                conv_cases_graph = pynini.string_file(
                    get_abs_path(
                        "nemo_text_processing.text_normalization.lang.zh.normalizer", 'data/char/upper_to_lower.tsv'
                    )
                )

            graph @= pynini.cdrewrite(conv_cases_graph, "", "", NEMO_SIGMA).optimize()

        if tag_oov:
            zh_charset_std = pynini.string_file(
                get_abs_path(
                    "nemo_text_processing.text_normalization.lang.zh.normalizer",
                    "data/char/charset_national_standard_2013_8105.tsv",
                )
            )
            zh_charset_ext = pynini.string_file(
                get_abs_path(
                    "nemo_text_processing.text_normalization.lang.zh.normalizer", "data/char/charset_extension.tsv"
                )
            )

            zh_charset = (
                zh_charset_std
                | zh_charset_ext
                | pynini.string_file(
                    get_abs_path(
                        "nemo_text_processing.text_normalization.lang.zh.normalizer", "data/char/punctuations_zh.tsv"
                    )
                )
            )
            en_charset = NEMO_DIGIT_ARABIC | NEMO_ALPHA | NEMO_PUNCT | NEMO_WHITE_SPACE
            charset = zh_charset | en_charset

            with open(
                get_abs_path("nemo_text_processing.text_normalization.lang.zh.normalizer", "data/char/oov_tags.tsv"),
                "r",
            ) as f:
                tags = f.readline().strip().split('\t')
                assert len(tags) == 2
                ltag, rtag = tags

            oov_charset = pynini.difference(utf8.VALID_UTF8_CHAR, charset)
            tag_oov_graph = pynutil.insert(ltag) + oov_charset + pynutil.insert(rtag)
            graph @= pynini.cdrewrite(tag_oov_graph, "", "", NEMO_SIGMA).optimize()

        self.fst = graph.optimize()
