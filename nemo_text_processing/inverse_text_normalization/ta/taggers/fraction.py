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
from nemo_text_processing.inverse_text_normalization.ta.utils import get_abs_path, insert_field, load_labels


class FractionFst(GraphFst):
    def __init__(self):
        super().__init__(name="fraction", kind="classify")

        cardinal_graph = CardinalFst().graph_no_exception

        # Numerator uses the cardinal grammar.
        numerator_graph = cardinal_graph

        # Load denominator suffix mappings from TSV.
        denominator_rules = pynini.string_file(get_abs_path("data/numbers/fraction_denominator.tsv"))

        denominator_rewrite = pynini.cdrewrite(
            denominator_rules,
            "",
            "[EOS]",
            NEMO_SIGMA,
        )

        denominator_graph = (denominator_rewrite @ cardinal_graph).optimize()

        # Load integer ending rewrite: ே -> ு
        integer_ending_rules = pynini.string_file(get_abs_path("data/numbers/fraction_integer_ending.tsv"))

        e_rewrite = pynini.cdrewrite(
            integer_ending_rules,
            "",
            "[EOS]",
            NEMO_SIGMA,
        )

        integer_e_graph = (e_rewrite @ cardinal_graph).optimize()

        space = pynutil.insert(" ")

        # General fraction: denominator followed by numerator.
        general = (
            insert_field("denominator", denominator_graph)
            + delete_space
            + space
            + insert_field("numerator", numerator_graph)
        ).optimize()

        # Load special and fused fraction forms from TSV.
        simple_pairs = []
        fused_pairs = []

        special_rows = load_labels(get_abs_path("data/numbers/fraction_special.tsv"))

        for row in special_rows:
            if not row:
                continue

            if len(row) != 4:
                raise ValueError(f"Invalid fraction_special.tsv row: {row}")

            spoken, integer_part, numerator, denominator = row

            if integer_part:
                fused_pairs.append(
                    (
                        spoken,
                        f'integer_part: "{integer_part}" '
                        f'denominator: "{denominator}" '
                        f'numerator: "{numerator}"',
                    )
                )
            else:
                simple_pairs.append(
                    (
                        spoken,
                        f'denominator: "{denominator}" ' f'numerator: "{numerator}"',
                    )
                )

        special = pynini.string_map(simple_pairs).optimize()
        fused = pynini.string_map(fused_pairs).optimize()

        # Ordinary fraction body: general or simple special fraction.
        fraction_body = (general | special).optimize()

        # Mixed fraction: "<integer> மற்றும் <fraction>"
        mixed_matrum = (
            insert_field("integer_part", cardinal_graph)
            + space
            + delete_space
            + pynutil.delete("மற்றும்")
            + delete_space
            + fraction_body
        )

        # Mixed fraction: "<integer>ே <fraction>"
        mixed_e = insert_field("integer_part", integer_e_graph) + space + delete_space + fraction_body

        # Keep fused forms separate from fraction_body.
        graph = (
            pynutil.add_weight(mixed_matrum, 0.9)
            | pynutil.add_weight(mixed_e, 0.9)
            | pynutil.add_weight(fused, 0.9)
            | fraction_body
        ).optimize()

        self.fst = self.add_tokens(graph).optimize()
