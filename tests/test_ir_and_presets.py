from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from mold_core import ArchitectureSpec, MoldProjectSpec, get_preset, list_presets
from mold_core.ir import PretrainStageConfig, TokenizerStageConfig


def test_mold_core_has_zero_torch_import() -> None:
    """Ensure `mold_core` stays 100% pure Python with no PyTorch import at runtime."""
    code = (
        "import sys; "
        "import mold_core; "
        "spec = mold_core.get_preset('llama-150m'); "
        "rep = mold_core.analyze(spec); "
        "gen = mold_core.generate_pytorch_project(spec); "
        "assert 'torch' not in sys.modules, 'mold_core must not import torch!'; "
        "assert rep.is_valid and len(gen.model_py) > 100"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_presets_roundtrip_json(tmp_path: Path) -> None:
    presets = list_presets()
    assert len(presets) == 6
    for spec in presets:
        out = spec.save_json(tmp_path / f"{spec.name}.json")
        reloaded = ArchitectureSpec.from_json_file(out)
        assert reloaded == spec


def test_project_yaml_roundtrip(tmp_path: Path) -> None:
    proj = MoldProjectSpec(
        project="tiny-demo",
        pipeline=[TokenizerStageConfig(vocab_size=16384), PretrainStageConfig()],
    )
    out = proj.save_yaml(tmp_path / "mold.yaml")
    reloaded = MoldProjectSpec.from_yaml_file(out)
    assert reloaded == proj


def test_get_preset_returns_independent_copy() -> None:
    a = get_preset("llama-150m")
    b = get_preset("llama-150m")
    a.d_model = 512
    assert b.d_model == 768
