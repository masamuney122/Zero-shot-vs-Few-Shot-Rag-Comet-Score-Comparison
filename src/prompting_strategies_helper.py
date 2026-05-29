"""
prompting_strategies_helper.py
────────────────────────────────
04_prompting_strategies.py içindeki fonksiyonları import edilebilir hale getirir.
"""

import sys
import os
import importlib.util
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

_spec = importlib.util.spec_from_file_location(
    "prompting_strategies",
    os.path.join(os.path.dirname(__file__), "04_prompting_strategies.py"),
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

build_zero_shot_prompt = _mod.build_zero_shot_prompt
build_few_shot_static_prompt = _mod.build_few_shot_static_prompt
build_cot_prompt = _mod.build_cot_prompt
build_maps_prompt = _mod.build_maps_prompt
build_rag_prompt = _mod.build_rag_prompt
build_rag_maps_prompt = _mod.build_rag_maps_prompt
extract_translation_from_output = _mod.extract_translation_from_output

__all__ = [
    "build_zero_shot_prompt",
    "build_few_shot_static_prompt",
    "build_cot_prompt",
    "build_maps_prompt",
    "build_rag_prompt",
    "build_rag_maps_prompt",
    "extract_translation_from_output",
]
