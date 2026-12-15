import pytest

from tt_nnunet_resenc.backends import DEFAULT_TILE_IO, tile_io


def test_tile_io_switch(monkeypatch):
    monkeypatch.delenv("NNUNET_RESENC_TILE_IO", raising=False)
    assert tile_io() == DEFAULT_TILE_IO == "device"
    monkeypatch.setenv("NNUNET_RESENC_TILE_IO", "Device")
    assert tile_io() == "device"
    monkeypatch.setenv("NNUNET_RESENC_TILE_IO", "pcie")
    with pytest.raises(ValueError, match="NNUNET_RESENC_TILE_IO"):
        tile_io()
