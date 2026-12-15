"""The standard-library smoke test (server/smoke_test.py) without a server."""


def test_smoke_wait_stops_when_server_exits():
    import subprocess
    import time

    from tt_nnunet_resenc.server.smoke_test import wait_ready

    p = subprocess.Popen(["true"])
    p.wait()
    t0 = time.monotonic()
    out = wait_ready("http://127.0.0.1:9", 600, pid=p.pid)
    assert out["status"] == "exited" and time.monotonic() - t0 < 5


def test_smoke_predict_timeout_is_configurable(monkeypatch):
    """--timeout sets the /predict wait."""
    from tt_nnunet_resenc.server import smoke_test
    seen = {}

    def fake_http(method, url, body=None, timeout=7200.0):
        seen.setdefault(url.rsplit("/", 1)[-1], []).append(timeout)
        return (200, {"backend": "tt", "profile": "accurate", "data": [1]}) if method == "GET" else (400, {})

    monkeypatch.setattr(smoke_test, "http", fake_http)
    monkeypatch.setattr(smoke_test, "wait_ready", lambda *a, **k: {"status": "ok"})
    smoke_test.main(["--timeout", "30000", "--profile", "accurate"])
    assert seen["predict"][0] == 30000.0
