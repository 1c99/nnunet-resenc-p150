"""H7: from_pretrained closes the device when any step after the open fails (build or warm-up, KeyboardInterrupt
included), so a retry can open it again. A fake device; no ttnn. Weights: the msd-spleen files from the Hub cache or
$NNUNET_RESENC_WEIGHTS_DIR (only plans and dataset are read before the failure)."""
import pytest

import tt_nnunet_resenc.tt as tt
from tt_nnunet_resenc.api import NnUNetResEnc


class FakeChip:
    opened = 0
    closed = 0


@pytest.fixture
def fake_device(monkeypatch):
    FakeChip.opened = FakeChip.closed = 0

    def open_device(device_id=0, dispatch=None):
        FakeChip.opened += 1
        return FakeChip()

    def close_device(force=False):
        FakeChip.closed += 1
    monkeypatch.setattr(tt, "open_device", open_device)
    monkeypatch.setattr(tt, "close_device", close_device)
    monkeypatch.setattr(tt, "device_info", lambda: {"dispatch": "worker", "grid": "11x10"})
    monkeypatch.setattr(NnUNetResEnc, "_model_dir", lambda self, name: None)
    return FakeChip


@pytest.mark.parametrize("exc", [RuntimeError("program build failed"), KeyboardInterrupt()])
def test_failed_build_closes_the_device(fake_device, monkeypatch, exc):
    def boom(self, name):
        raise exc
    monkeypatch.setattr(NnUNetResEnc, "_runtime", boom)
    with pytest.raises(type(exc)):
        NnUNetResEnc.from_pretrained(backend="tt")
    assert (fake_device.opened, fake_device.closed) == (1, 1)


def test_failed_warmup_closes_the_device(fake_device, monkeypatch):
    monkeypatch.setattr(NnUNetResEnc, "_runtime", lambda self, name: None)

    def boom(self, names):
        raise RuntimeError("NOC0 is hung")
    monkeypatch.setattr(NnUNetResEnc, "_warm_up", boom)
    with pytest.raises(RuntimeError, match="NOC0"):
        NnUNetResEnc.from_pretrained(backend="tt")
    assert (fake_device.opened, fake_device.closed) == (1, 1)
    monkeypatch.setattr(NnUNetResEnc, "_warm_up", lambda self, names: None)
    NnUNetResEnc.from_pretrained(backend="tt").close()
    assert (fake_device.opened, fake_device.closed) == (2, 2)
