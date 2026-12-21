# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0


import pynini
from pynini.lib import pynutil

from nemo_text_processing.inverse_text_normalization.ta.graph_utils import GraphFst, delete_space
from nemo_text_processing.inverse_text_normalization.ta.utils import delete_field


class FractionFst(GraphFst):
    def __init__(self):
        super().__init__(name="fraction", kind="verbalize")

        digits = pynini.union(
            "௦",
            "௧",
            "௨",
            "௩",
            "௪",
            "௫",
            "௬",
            "௭",
            "௮",
            "௯",
        )
        number = pynini.closure(digits, 1).optimize()

        numerator = delete_field("numerator", number)
        denominator = delete_field("denominator", number)
        integer_part = delete_field("integer_part", number)

        # Simple fraction: numerator / denominator
        simple = numerator + delete_space + pynutil.insert("/") + denominator

        # Mixed fraction: integer numerator / denominator
        mixed = integer_part + delete_space + pynutil.insert(" ") + simple

        graph = pynutil.delete("fraction {") + delete_space + (mixed | simple) + delete_space + pynutil.delete("}")

        self.fst = graph.optimize()
