import pytest


@pytest.fixture(scope="session")
def device():
    pytest.importorskip("ttnn")
    from tt_nnunet_resenc.tt import close_device, open_device
    yield open_device(0)
    close_device()
