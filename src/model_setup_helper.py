"""
model_setup_helper.py
─────────────────────
02_model_setup.py içindeki fonksiyonları import edilebilir hale getirir.
Diğer scriptler bu modülü kullanarak model fonksiyonlarına erişir.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# 02_model_setup içindeki fonksiyonları doğrudan import et
import importlib.util
import os

_spec = importlib.util.spec_from_file_location(
    "model_setup",
    os.path.join(os.path.dirname(__file__), "02_model_setup.py"),
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

load_model_and_tokenizer = _mod.load_model_and_tokenizer
generate_text = _mod.generate_text
get_bnb_config = _mod.get_bnb_config

__all__ = ["load_model_and_tokenizer", "generate_text", "get_bnb_config"]
