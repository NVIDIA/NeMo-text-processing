# Copyright (c) 2026, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0


import pynini
from pynini.lib import pynutil

from nemo_text_processing.inverse_text_normalization.ta.graph_utils import NEMO_SIGMA, GraphFst, delete_space
from nemo_text_processing.inverse_text_normalization.ta.taggers.cardinal import CardinalFst


class FractionFst(GraphFst):
    def __init__(self):
        super().__init__(name="fraction", kind="classify")

        cardinal_graph = CardinalFst().graph_no_exception

        # Normalize fused 90-series forms in fraction numerators.
        # Example: தொண்ணூற்றிநான்கு -> தொண்ணூற்று நான்கு

        numerator_graph = cardinal_graph

        # Denominator: locative suffix (-இல்) -> base cardinal word
        denominator_rules = pynini.union(
            pynini.cross("ஒன்றில்", "ஒன்று"),
            pynini.cross("பத்தில்", "பத்து"),
            pynini.cross("ஆயிரத்தில்", "ஆயிரம்"),
            pynini.cross("இலட்சத்தில்", "இலட்சம்"),
            pynini.cross("லட்சத்தில்", "லட்சம்"),
            pynini.cross("கோடியில்", "கோடி"),
            pynini.cross("ன்றில்", "ன்று"),
            pynini.cross("தில்", "து"),
            pynini.cross("ற்றில்", "று"),
            pynini.cross("த்தில்", "ம்"),
            pynini.cross("ில்", "ு"),
        )

        denominator_rewrite = pynini.cdrewrite(
            denominator_rules,
            "",
            "[EOS]",
            NEMO_SIGMA,
        )
        denominator_graph = (denominator_rewrite @ cardinal_graph).optimize()

        # Integer part ending in -ே: மூன்றே -> மூன்று
        e_rewrite = pynini.cdrewrite(
            pynini.cross("ே", "ு"),
            "",
            "[EOS]",
            NEMO_SIGMA,
        )
        integer_e_graph = (e_rewrite @ cardinal_graph).optimize()

        def field(name, graph):
            return pynutil.insert(f'{name}: "') + graph + pynutil.insert('"')

        space = pynutil.insert(" ")

        # General fraction: denominator followed by numerator
        general = (
            field("denominator", denominator_graph) + delete_space + space + field("numerator", numerator_graph)
        ).optimize()

        for text in [
            "மூன்றில் இருநூற்று தொண்ணூற்றிரண்டு",
            "நூற்று எண்பத்தொன்பதில் தொண்ணூற்றிரண்டு",
            "எழுபத்தொன்றில் தொண்ணூற்றிரண்டு",
        ]:
            result = pynini.compose(text, general)
            print(
                "GENERAL:",
                text,
                "=>",
                result.string() if result.start() != pynini.NO_STATE_ID else "NO MATCH",
            )

        def frac(word, n, d):
            return pynini.cross(
                word,
                f'denominator: "{d}" numerator: "{n}"',
            )

        # Special fractions
        special = pynini.union(
            frac("அரை", "௧", "௨"),
            frac("முக்கால்", "௩", "௪"),
            frac("கால்", "௧", "௪"),
        ).optimize()

        fraction_body = (general | special).optimize()

        # Mixed fraction: "<integer> மற்றும் <fraction>"
        mixed_matrum = (
            field("integer_part", cardinal_graph)
            + space
            + delete_space
            + pynutil.delete("மற்றும்")
            + delete_space
            + fraction_body
        )

        # Mixed fraction: "<integer>ே <fraction>"
        mixed_e = field("integer_part", integer_e_graph) + space + delete_space + fraction_body

        # Fused N-and-a-half forms
        fused_pairs = [
            ("ஒன்றரை", "௧"),
            ("இரண்டரை", "௨"),
            ("மூன்றரை", "௩"),
            ("நான்கரை", "௪"),
            ("ஐந்தரை", "௫"),
            ("ஆறரை", "௬"),
            ("ஏழரை", "௭"),
            ("எட்டரை", "௮"),
            ("ஒன்பதரை", "௯"),
            ("பத்தரை", "௧௦"),
        ]

        fused = pynini.union(
            *[
                pynini.cross(
                    word,
                    f'integer_part: "{number}" denominator: "௨" numerator: "௧"',
                )
                for word, number in fused_pairs
            ]
        ).optimize()

        graph = (
            pynutil.add_weight(mixed_matrum, 0.9)
            | pynutil.add_weight(mixed_e, 0.9)
            | pynutil.add_weight(fused, 0.9)
            | fraction_body
        ).optimize()

        self.fst = self.add_tokens(graph).optimize()
