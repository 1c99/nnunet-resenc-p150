"""cpu_fp32 Python API on the shipped sample: matches its stored fp32 reference, and /predict returns what model()
returns. The sample's weights (msd-spleen, 271 MB) come from the Hub at the pinned revision, or from
$NNUNET_RESENC_WEIGHTS_DIR."""
import base64
import json
from pathlib import Path

import pytest
import torch

from tt_nnunet_resenc.api import InputError, NnUNetResEnc

SAMPLES = Path(__file__).resolve().parents[1] / "samples"
REF = json.loads((SAMPLES / "sample.reference.json").read_text())
FILES = [SAMPLES / f for f in REF["images"]]


def _body(**kw):
    return {"images": [{"format": "nifti", "data": base64.b64encode(f.read_bytes()).decode()} for f in FILES],
            "variant": REF["variant"], **kw}


@pytest.fixture(scope="module")
def model():
    with NnUNetResEnc.from_pretrained(backend="cpu_fp32", variant=REF["variant"], warmup=False) as m:
        yield m


def test_sample_matches_reference(model):
    import SimpleITK as sitk
    out = model([str(f) for f in FILES])
    golden = sitk.GetArrayFromImage(sitk.ReadImage(str(SAMPLES / REF["reference_seg"])))
    agreement = float((out.labels_zyx == golden).mean())
    assert list(out.labels_zyx.shape) == REF["shape_zyx"]
    assert agreement == 1.0 and out.to_dict(False)["label_image_sha256"] == REF["label_image_sha256"], agreement
    assert out.n_tiles == REF["n_tiles"] and out.network_input_shape == REF["network_input_shape"]


def test_predict_equals_model_call(model, monkeypatch):
    pytest.importorskip("fastapi")
    monkeypatch.setattr(model, "close", lambda: None)
    from fastapi.testclient import TestClient
    from tt_nnunet_resenc.server.app import create_app
    direct = model([f.read_bytes() for f in FILES]).to_dict()
    with TestClient(create_app(model_factory=lambda cfg: model)) as c:
        served = c.post("/predict", json=_body()).json()
    timing_direct, timing_served = direct.pop("timing_ms"), served.pop("timing_ms")
    assert served == direct
    assert {"decode", "model_call", "total"} <= set(timing_served) and set(timing_direct) <= set(timing_served)


def test_channel_order_and_count_are_checked(model):
    with pytest.raises(InputError, match="expected 1 channel"):
        model([str(FILES[0])] * 2)
    with pytest.raises(InputError, match="unknown variant"):
        model([str(f) for f in FILES], variant="nope")


def test_backend_and_profile_validated():
    with pytest.raises(ValueError, match="backend"):
        NnUNetResEnc.from_pretrained(backend="gpu")
    with pytest.raises(ValueError, match="profile"):
        NnUNetResEnc.from_pretrained(backend="cpu_fp32", profile="turbo")
    with pytest.raises(ValueError, match="unknown variant"):
        NnUNetResEnc.from_pretrained(backend="cpu_fp32", variant="nope")


def test_nan_network_output_is_a_500_naming_it(model, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from tt_nnunet_resenc.server.app import create_app
    monkeypatch.setattr(model, "close", lambda: None)
    bundle, _ = model._runtime(REF["variant"])
    nan = lambda x: torch.full((1, bundle.num_classes, *x.shape[2:]), float("nan"))  # noqa: E731
    monkeypatch.setitem(model._runtimes, REF["variant"], (bundle, nan))
    with TestClient(create_app(model_factory=lambda cfg: model)) as c:
        r = c.post("/predict", json=_body(return_segmentation=False))
    assert r.status_code == 500 and "not finite" in r.json()["detail"], (r.status_code, r.text[:300])


def test_weights_are_checked_before_use(tmp_path):
    """A local weights directory whose checkpoint differs from variants.json is refused before any load."""
    from tt_nnunet_resenc.variants import load_registry, plans_files
    from tt_nnunet_resenc.weights import WeightStore
    v = load_registry().variant(REF["variant"])
    d = tmp_path / v.repo.split("/")[1] / v.model_dir
    (d / f"fold_{v.fold}").mkdir(parents=True)
    for rel, p in plans_files(v.name).items():
        (d / rel).write_bytes(p.read_bytes())
    (d / v.checkpoint).write_bytes(b"not the checkpoint")
    with pytest.raises(RuntimeError, match="sha256"):
        WeightStore(tmp_path).model_dir(v)
