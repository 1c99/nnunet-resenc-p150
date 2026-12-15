"""tt/tile_io.forward with a fake ttnn: device buffers are freed when the network forward or the read-back raises."""
import importlib
import sys
import types
from unittest import mock

import pytest
import torch

ENGINE = ("tt_nnunet_resenc.tt.tile_io", "tt_nnunet_resenc.tt.trace", "tt_nnunet_resenc.tt.ops",
          "tt_nnunet_resenc.tt.fused_norm", "tt_nnunet_resenc.tt.layout")


class FakeTtnn(types.ModuleType):
    def __init__(self):
        super().__init__("ttnn")
        self.freed = []
        self.deallocate = self.freed.append

    def __getattr__(self, name):
        return mock.MagicMock(name=f"ttnn.{name}")


@pytest.fixture
def tile_io(monkeypatch):
    fake = FakeTtnn()
    monkeypatch.setitem(sys.modules, "ttnn", fake)
    saved = {m: sys.modules.pop(m) for m in ENGINE if m in sys.modules}
    try:
        mod = importlib.import_module("tt_nnunet_resenc.tt.tile_io")
        monkeypatch.setattr(importlib.import_module("tt_nnunet_resenc.tt.trace"), "release", lambda: None)
        yield mod, fake
    finally:
        for m in ENGINE:
            sys.modules.pop(m, None)
        sys.modules.update(saved)


def test_the_input_is_freed_when_the_forward_raises(tile_io, monkeypatch):
    mod, fake = tile_io
    x_dev = object()
    monkeypatch.setattr(mod, "upload", lambda x, device: x_dev)
    net = mock.MagicMock()
    net.forward_device.side_effect = RuntimeError("device op failed")
    with pytest.raises(RuntimeError, match="device op failed"):
        mod.forward(net, torch.zeros(1, 1, 2, 2, 2))
    assert fake.freed == [x_dev]


def test_the_logits_are_freed_when_the_read_back_raises(tile_io, monkeypatch):
    mod, fake = tile_io
    x_dev, logits = object(), object()
    monkeypatch.setattr(mod, "upload", lambda x, device: x_dev)
    monkeypatch.setattr(mod, "download", mock.MagicMock(side_effect=RuntimeError("read-back failed")))
    net = mock.MagicMock()
    net.forward_device.return_value = {"logits": logits}
    with pytest.raises(RuntimeError, match="read-back failed"):
        mod.forward(net, torch.zeros(1, 1, 2, 2, 2))
    assert fake.freed == [x_dev, logits]
