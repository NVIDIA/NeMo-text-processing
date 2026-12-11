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

from nemo_text_processing.text_normalization.base.verbalizers.postprocess import (
    PostProcessingFst as BasePostProcessingFst,
)
from nemo_text_processing.text_normalization.lang.hi.normalizer.taggers.punctuation import PunctuationFst


class PostProcessingFst(BasePostProcessingFst):
    """
    Finite state transducer that post-processes an entire sentence after verbalization is complete: no space before any
    punctuation mark but quotes, dashes and opening brackets, and none after an opening bracket.

    Args:
        weight: weight of the grammar in the post-processor's union
    """

    def __init__(self, weight: float = 0):
        super().__init__(
            rules=[
                (
                    " ",
                    "",
                    "",
                    list(
                        {
                            m
                            for m in PunctuationFst().punct_marks
                            if m not in ["'", "\"", "«", "-", "—", "<", "{", "(", r"\["]
                        }
                        | {"।", ",", ".", ";", ":", "!", "?"}
                    ),
                ),
                (" ", "", ["<", "{", "(", r"\["], ""),
            ],
            weight=weight,
        )
