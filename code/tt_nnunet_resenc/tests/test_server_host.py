"""The HTTP contract with a stub model: routes, error codes, /v1/models, startup failure. No device, no weights."""
import base64

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from tt_nnunet_resenc.api import InputError, SegmentationOutput  # noqa: E402
from tt_nnunet_resenc.server.app import create_app, parse_mesh_shape  # noqa: E402


class Prepared(list):
    closed = 0

    def close(self):
        Prepared.closed += 1


class StubModel:
    backend, profile = "cpu_fp32", None
    info = {"variant": "spider", "variants": ["spider"], "precision": "stub", "weights": {"repo": "org/weights"}}
    device_info = {"backend": "cpu_fp32", "device": "cpu"}
    closed = False

    def __init__(self, cfg=None):
        self.calls = []

    def prepare(self, raw, variant=None):
        if raw == [b"hostile header"]:
            raise InputError("the image has 10^12 voxels after resampling")
        return Prepared(raw)

    def __call__(self, raw, variant=None):
        self.calls.append((raw, variant))
        if variant == "bad":
            raise InputError("unknown variant 'bad'")
        if variant == "boom":
            raise RuntimeError("device fell over")
        labels = np.zeros((4, 3, 2), np.uint8)
        labels[1, 1, 1] = 5
        return SegmentationOutput(variant or "spider", labels, b"gz", {5: "disc"}, [4, 3, 2], 1, "cpu_fp32", None,
                                  {"call": 1.0})

    def close(self):
        StubModel.closed = True


def _client(factory=StubModel):
    return TestClient(create_app(model_factory=factory))


def _img(raw=b"nifti bytes"):
    return {"format": "nifti", "data": base64.b64encode(raw).decode()}


def _req(**kw):
    return {"images": [_img()], **kw}


def test_routes_and_predict():
    with _client() as c:
        assert c.get("/").json()["routes"] == ["/health", "/v1/health", "/info", "/v1/models", "/predict"]
        h = c.get("/health").json()
        assert h["status"] == "ok" and h["backend"] == "cpu_fp32" and c.get("/v1/health").json() == h
        info = c.get("/info").json()
        assert info["backend"] == "cpu_fp32" and info["variants"] == ["spider"]
        assert info["source"]["repo"] == "1c99/nnunet-resenc-p150"
        m = c.get("/v1/models").json()
        assert m["object"] == "list" and m["data"][0] == {"id": "org/weights", "object": "model", "owned_by": "1c99"}
        closed = Prepared.closed
        r = c.post("/predict", json=_req(variant="msd-spleen"))
        assert r.status_code == 200
        assert Prepared.closed == closed + 1, "the prepared channel files were not removed"
        body = r.json()
        assert body["variant"] == "msd-spleen" and body["voxel_counts"] == {"disc": 1}
        assert {"decode", "lock_wait", "model_call", "total"} <= set(body["timing_ms"])
        assert "segmentation" in body
        assert "segmentation" not in c.post("/predict", json=_req(return_segmentation=False)).json()
    assert StubModel.closed


@pytest.mark.parametrize("body,code", [
    ({"images": [{"format": "nifti", "data": "not base64!"}]}, 400),
    ({"images": [{"format": "nifti", "data": ""}]}, 400),
    ({"images": []}, 400),
    ({"images": [_img()] * 5}, 400),
    (_req(variant="bad"), 400),
    (_req(variant="boom"), 500),
    (_req(unknown_field=1), 422),
    ({"image": _img()}, 422),
    ({"images": [{"format": "dicom", "data": "AA=="}]}, 422),
])
def test_errors(body, code):
    with _client() as c:
        assert c.post("/predict", json=body).status_code == code


def test_startup_failure_raises_no_fallback():
    def broken(cfg):
        raise RuntimeError("no device")
    with pytest.raises(RuntimeError, match="no device"):
        with _client(broken):
            pass


def test_multichip_mesh_refused(monkeypatch):
    monkeypatch.setenv("TT_MESH_SHAPE", "1x2")
    with pytest.raises(RuntimeError, match="multi-chip"):
        with _client():
            pass


def test_parse_mesh_shape():
    assert parse_mesh_shape("1x1") == parse_mesh_shape("(1, 1)") == parse_mesh_shape("1,1") == parse_mesh_shape(None) == (1, 1)
    with pytest.raises(RuntimeError):
        parse_mesh_shape("one")


@pytest.mark.parametrize("backend, profile, shown", [("cpu_fp32", "accurate", None), ("tt", "fast", "fast")])
def test_info_profile_only_for_tt(backend, profile, shown):
    stub = type("S", (StubModel,), {"backend": backend, "profile": profile})
    with _client(stub) as c:
        assert c.get("/info").json()["profile"] == shown
        assert c.get("/health").json()["profile"] == shown


def test_input_is_refused_without_waiting_for_the_device_lock():
    import threading
    app = create_app(model_factory=StubModel)
    with TestClient(app) as c:
        app.state.ts.lock.acquire()
        try:
            done = {}
            t = threading.Thread(target=lambda: done.update(r=c.post("/predict", json={
                "images": [_img(b"hostile header")]})))
            t.start()
            t.join(5)
            assert "r" in done, "a request that fails validation waited for the device lock"
            assert done["r"].status_code == 400 and "voxels" in done["r"].json()["detail"]
        finally:
            app.state.ts.lock.release()
            t.join(5)


@pytest.mark.parametrize("chunked", [False, True])
def test_body_over_the_limit_is_413_before_parsing(monkeypatch, chunked):
    monkeypatch.setenv("NNUNET_RESENC_MAX_BODY_MB", "0.01")
    body = ('{"images": [{"format": "nifti", "data": "' + "A" * 40_000 + '"}]}').encode()
    content = iter([body[i:i + 4096] for i in range(0, len(body), 4096)]) if chunked else body
    with _client() as c:
        r = c.post("/predict", content=content, headers={"content-type": "application/json"})
    assert r.status_code == 413, r.text


def test_health_answers_while_every_worker_thread_waits_on_the_device(monkeypatch):
    import threading
    import time

    monkeypatch.setenv("NNUNET_RESENC_MAX_QUEUE", "100")     # more admitted requests than worker threads
    release = threading.Event()

    class Busy(StubModel):
        def __call__(self, raw, variant=None):
            release.wait(20)
            return super().__call__(raw, variant)

    app = create_app(model_factory=Busy)
    with TestClient(app) as c:
        threads = [threading.Thread(target=lambda: c.post("/predict", json=_req())) for _ in range(45)]
        for t in threads:
            t.start()
        try:
            time.sleep(1.0)
            out = {}
            h = threading.Thread(target=lambda: out.update(r=c.get("/health"), i=c.get("/info")))
            t0 = time.monotonic()
            h.start()
            h.join(5)
            assert "i" in out, "/health and /info starve behind requests blocked on the device"
            assert out["r"].status_code == 200 and time.monotonic() - t0 < 5
        finally:
            release.set()
            for t in threads:
                t.join(30)


def test_predict_beyond_the_queue_bound_is_503_with_retry_after(monkeypatch):
    import threading
    import time

    monkeypatch.setenv("NNUNET_RESENC_MAX_QUEUE", "3")
    release, prepared = threading.Event(), []

    class Busy(StubModel):
        def prepare(self, raw, variant=None):
            prepared.append(raw)
            return super().prepare(raw, variant)

        def __call__(self, raw, variant=None):
            release.wait(20)
            return super().__call__(raw, variant)

    with _client(Busy) as c:
        codes = []
        threads = [threading.Thread(target=lambda: codes.append(c.post("/predict", json=_req()).status_code))
                   for _ in range(3)]
        for t in threads:
            t.start()
        try:
            deadline = time.monotonic() + 10
            while len(prepared) < 3 and time.monotonic() < deadline:
                time.sleep(0.02)
            assert len(prepared) == 3, "the admitted requests never reached prepare()"
            extra = c.post("/predict", json=_req())
            assert extra.status_code == 503, extra.text
            assert int(extra.headers["retry-after"]) > 0
            assert len(prepared) == 3, "a refused request decoded its image"
        finally:
            release.set()
            for t in threads:
                t.join(30)
        assert codes == [200, 200, 200]
        assert c.post("/predict", json=_req()).status_code == 200


def test_a_failed_predict_frees_its_queue_slot(monkeypatch):
    monkeypatch.setenv("NNUNET_RESENC_MAX_QUEUE", "1")
    with _client() as c:
        for body, code in [(_req(variant="bad"), 400), (_req(variant="boom"), 500), (_req(unknown_field=1), 422)]:
            assert c.post("/predict", json=body).status_code == code
        assert c.post("/predict", json=_req()).status_code == 200


def test_a_variant_not_preloaded_is_built_on_the_device_only_under_the_lock(monkeypatch):
    """prepare() runs before the device lock, so it must stay on the host; the TtUNet build of a cold variant happens
    inside the locked model call."""
    from types import SimpleNamespace

    from tt_nnunet_resenc import backends
    from tt_nnunet_resenc.api import NnUNetResEnc
    from tt_nnunet_resenc.host import pipeline
    from tt_nnunet_resenc.reference import model as reference
    from tt_nnunet_resenc.variants import load_registry

    registry = load_registry()
    cold = next(n for n in registry.variants if n != registry.default)
    store = SimpleNamespace(source="fake", model_dir=lambda v, repo, rev: f"/weights/{v.name}")
    model = NnUNetResEnc(registry, store, "tt", "accurate", 0, registry.default)
    app = create_app(model_factory=lambda cfg: model)
    builds = []

    def fake_make_forward(bundle, backend, profile, device):
        builds.append(app.state.ts.lock.locked())
        return lambda x: x

    monkeypatch.setattr(reference, "load_bundle", lambda d, ckpt, conf: SimpleNamespace(dataset_json={"labels": {}}))
    monkeypatch.setattr(backends, "make_forward", fake_make_forward)
    monkeypatch.setattr(pipeline, "prepare_inputs", lambda images, bundle, channels: Prepared(images))
    monkeypatch.setattr(pipeline, "segment", lambda prepared, bundle, forward: SimpleNamespace(
        labels_zyx=np.zeros((2, 2, 2), np.uint8), nifti_gz=b"gz", network_input_shape=[2, 2, 2], n_tiles=1,
        timings_s={}))

    model.prepare([b"nifti"], variant=cold)
    assert builds == [], "prepare() built the network on the device"
    with TestClient(app) as c:
        r = c.post("/predict", json=_req(variant=cold))
    assert r.status_code == 200, r.text[:300]
    assert builds == [True], "the cold variant was not built exactly once, under the device lock"
