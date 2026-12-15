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

        def field(name):
            return pynutil.delete(f'{name}: "') + number + pynutil.delete('"')

        numerator = field("numerator")
        denominator = field("denominator")
        integer_part = field("integer_part")

        # Simple fraction: numerator / denominator
        simple = numerator + delete_space + pynutil.insert("/") + denominator

        # Mixed fraction: integer numerator / denominator
        mixed = integer_part + delete_space + pynutil.insert(" ") + simple

        graph = pynutil.delete("fraction {") + delete_space + (mixed | simple) + delete_space + pynutil.delete("}")

        self.fst = graph.optimize()
