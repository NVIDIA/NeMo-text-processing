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
from pynini.lib import pynutil

from nemo_text_processing.text_normalization.base.graph_utils import NEMO_DIGIT_ARABIC, NEMO_NOT_SPACE
from nemo_text_processing.text_normalization.base.verbalizers.postprocess import (
    PostProcessingFst as BasePostProcessingFst,
)
from nemo_text_processing.text_normalization.lang.ja.graph_utils import (
    NEMO_NARROW_NON_BREAK_SPACE,
    NEMO_SIGMA,
    NEMO_SPACE,
)


class PostProcessingFst(BasePostProcessingFst):
    """
    Finite state transducer that post-processing an entire sentence after verbalization is complete, e.g.
    removes extra spaces around punctuation marks " ( one hundred and twenty three ) " -> "(one hundred and twenty three)"
    """

    def get_punct_postprocess_graph(self):
        """
        Returns graph to post process punctuation marks.

        {``} quotes are converted to {"}. Note, if there are spaces around single quote {'}, they will be kept.
        By default, a space is added after a punctuation mark, and spaces are removed before punctuation marks.
        """

        apply_narrow_space = pynini.cdrewrite(
            pynini.cross(NEMO_SPACE, NEMO_NARROW_NON_BREAK_SPACE),
            NEMO_DIGIT_ARABIC,
            (pynini.closure(NEMO_DIGIT_ARABIC, 1) + pynini.accep("/") + pynini.closure(NEMO_DIGIT_ARABIC, 1)),
            NEMO_SIGMA,
        )
        # converting space between digit and digit/digit to narow space
        delete_regular_space = pynini.cdrewrite(pynutil.delete(NEMO_SPACE), NEMO_NOT_SPACE, NEMO_NOT_SPACE, NEMO_SIGMA)
        # deleting all normal spaces
        reapply_regular_space = pynini.cdrewrite(
            pynini.cross(NEMO_NARROW_NON_BREAK_SPACE, NEMO_SPACE),
            NEMO_DIGIT_ARABIC,
            (pynini.closure(NEMO_DIGIT_ARABIC, 1) + pynini.accep("/") + pynini.closure(NEMO_DIGIT_ARABIC, 1)),
            NEMO_SIGMA,
        )
        # convert narrow space to normal space

        remove_space_around_single_quote = apply_narrow_space @ delete_regular_space @ reapply_regular_space

        # this works if spaces in between (good)
        # delete space between 2 NEMO_NOT_SPACE（left and right to the space) that are with in a content of NEMO_SIGMA

        graph = remove_space_around_single_quote.optimize()

        return graph
