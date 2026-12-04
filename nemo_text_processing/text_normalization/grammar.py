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

import importlib
import importlib.util
from typing import Optional


class Grammar:
    """A language's grammar class, found at nemo_text_processing.text_normalization.<lang>.<module>.<name>
    (or inverse_text_normalization when inverse=True)."""

    module: str = ""
    name: str = ""

    @classmethod
    def find(
        cls, lang: str, module: Optional[str] = None, name: Optional[str] = None, inverse: bool = False
    ) -> Optional[type]:
        """
        The grammar class, or None if <lang> doesn't have that module.
        Raises NotImplementedError if there is no <lang> package at all.
        """
        grammars = "inverse_text_normalization" if inverse else "text_normalization"
        if importlib.util.find_spec(f"nemo_text_processing.{grammars}.{lang}") is None:
            raise NotImplementedError(f"Language {lang} has not been supported yet.")
        path = f"nemo_text_processing.{grammars}.{lang}.{module or cls.module}"
        return getattr(importlib.import_module(path), name or cls.name) if importlib.util.find_spec(path) else None

    @classmethod
    def build(
        cls,
        lang: str,
        module: Optional[str] = None,
        inverse: bool = False,
        deterministic: Optional[bool] = None,
        cache_dir: Optional[str] = None,
        overwrite_cache: Optional[bool] = None,
        **kwargs,
    ):
        """
        Builds the grammar, or returns None if <lang> doesn't have it.
        deterministic/cache_dir/overwrite_cache are only passed when given: TN post-processors don't take
        deterministic, and most ITN grammars take none of them. deterministic is never passed when inverse=True.
        """
        Fst = cls.find(lang, module, inverse=inverse)
        given = {
            k: v
            for k, v in (
                ("deterministic", None if inverse else deterministic),
                ("cache_dir", cache_dir),
                ("overwrite_cache", overwrite_cache),
            )
            if v is not None
        }
        return Fst(**given, **kwargs) if Fst else None


class Tagger(Grammar):
    module = "taggers.tokenize_and_classify"
    name = "ClassifyFst"

    @classmethod
    def build(
        cls,
        lang: str,
        lm: bool = False,
        inverse: bool = False,
        deterministic: bool = True,
        **kwargs,
    ):
        """With deterministic=False, uses <module>_lm (lm=True) or <module>_with_audio instead when <lang> has it."""
        module = None if deterministic else f"{cls.module}_{'lm' if lm else 'with_audio'}"
        module = module if module and cls.find(lang, module, inverse=inverse) else None
        return super().build(lang, module, inverse=inverse, deterministic=deterministic, **kwargs)


class Verbalizer(Grammar):
    module = "verbalizers.verbalize_final"
    name = "VerbalizeFinalFst"

    @classmethod
    def build(
        cls,
        lang: str,
        inverse: bool = False,
        cache_dir: Optional[str] = None,
        overwrite_cache: Optional[bool] = None,
        **kwargs,
    ):
        """ITN verbalizers are built without cache_dir/overwrite_cache: most take no arguments."""
        if inverse:
            cache_dir = overwrite_cache = None
        return super().build(lang, inverse=inverse, cache_dir=cache_dir, overwrite_cache=overwrite_cache, **kwargs)


class PostProcessor(Grammar):
    module = "verbalizers.post_processing"
    name = "PostProcessingFst"
