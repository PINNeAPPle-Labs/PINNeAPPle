import asyncio
import shutil

import pytest

from pinneapple_tools.automation.adapters.solidcraft import generate_box


@pytest.mark.parametrize("length", [0, -1, float("nan"), float("inf")])
def test_invalid_dimensions(tmp_path, length):
    with pytest.raises(ValueError):
        asyncio.run(generate_box(tmp_path / "box", length, 5, 2))


@pytest.mark.skipif(shutil.which("solidcraft-cli") is None,
                    reason="SolidCraft CLI not installed")
def test_real_solidcraft_box(tmp_path):
    pytest.importorskip("mcp")
    result = asyncio.run(generate_box(tmp_path / "box", 10, 5, 2))
    assert result["volume_mm3"] == pytest.approx(100)
    assert (tmp_path / "box" / "box.step").stat().st_size > 0
    assert (tmp_path / "box" / "box.sc").stat().st_size > 0
