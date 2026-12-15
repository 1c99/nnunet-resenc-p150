"""Every refusal of host/pipeline.prepare_inputs, decided from the headers before any voxel is resampled (H2)."""
import gzip
import json
import types

import numpy as np
import pytest
import SimpleITK as sitk

from tt_nnunet_resenc.host.pipeline import InputError, prepare_inputs
from tt_nnunet_resenc.variants import load_registry, plans_files


def plans_only(name):
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    pm = PlansManager(json.loads(plans_files(name)["plans.json"].read_text()))
    return types.SimpleNamespace(plans_manager=pm, configuration_manager=pm.get_configuration("3d_fullres"))


def nii(tmp_path, name, shape_zyx=(8, 9, 10), spacing_xyz=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0), gz=True):
    img = sitk.GetImageFromArray(np.zeros(shape_zyx, np.int16))
    img.SetSpacing(spacing_xyz)
    img.SetOrigin(origin)
    p = tmp_path / (name + (".nii.gz" if gz else ".nii"))
    sitk.WriteImage(img, str(p))
    return p


@pytest.fixture
def isles():
    return plans_only("isles2022"), load_registry().variant("isles2022").channels


def test_two_matching_channels_pass(tmp_path, isles):
    b, ch = isles
    p = prepare_inputs([nii(tmp_path, "a"), nii(tmp_path, "b").read_bytes()], b, ch)
    try:
        assert p.size_xyz == (10, 9, 8) and len(p.files) == 2
    finally:
        p.close()


@pytest.mark.parametrize("bad, match", [
    ("one channel", "expected 2 channel"),
    ("origin", "different geometry"),
    ("spacing", "outside"),
    ("not nifti", "single-file NIfTI"),
    ("truncated gzip", "truncated gzip"),
])
def test_refusals(tmp_path, isles, bad, match):
    b, ch = isles
    a = nii(tmp_path, "a")
    if bad == "one channel":
        images = [a]
    elif bad == "origin":
        images = [a, nii(tmp_path, "b", origin=(5.0, 0.0, 0.0))]
    elif bad == "spacing":
        images = [nii(tmp_path, "c", spacing_xyz=(1.0, 1.0, 80.0))] * 2
    elif bad == "not nifti":
        images = [b"plain bytes", a]
    else:
        images = [a.read_bytes()[:-20], a]
    with pytest.raises(InputError, match=match):
        prepare_inputs(images, b, ch)


def test_decompressed_size_cap(tmp_path, isles, monkeypatch):
    monkeypatch.setenv("NNUNET_RESENC_MAX_NIFTI_MB", "0.001")
    b, ch = isles
    with pytest.raises(InputError, match="decompresses to more than"):
        prepare_inputs([nii(tmp_path, "a")] * 2, b, ch)


def test_gzip_bomb_is_cut_at_the_cap(isles, monkeypatch):
    monkeypatch.setenv("NNUNET_RESENC_MAX_NIFTI_MB", "1")
    b, ch = isles
    bomb = gzip.compress(b"\0" * (64 << 20))
    with pytest.raises(InputError, match="decompresses to more than 1 MB"):
        prepare_inputs([bomb, bomb], b, ch)


def test_input_voxel_cap(tmp_path, isles, monkeypatch):
    monkeypatch.setenv("NNUNET_RESENC_MAX_INPUT_VOXELS", "100")
    b, ch = isles
    with pytest.raises(InputError, match="NNUNET_RESENC_MAX_INPUT_VOXELS"):
        prepare_inputs([nii(tmp_path, "a")] * 2, b, ch)


def test_resampled_voxel_cap_uses_the_network_spacing(tmp_path, isles, monkeypatch):
    """ISLES runs at 2 mm: a 10x9x8 image at 1 mm becomes 5x4x4 = 80 voxels (nnU-Net rounds each axis half to even)."""
    b, ch = isles
    monkeypatch.setenv("NNUNET_RESENC_MAX_VOXELS", "80")
    prepare_inputs([nii(tmp_path, "a")] * 2, b, ch).close()
    monkeypatch.setenv("NNUNET_RESENC_MAX_VOXELS", "79")
    with pytest.raises(InputError, match="network spacing"):
        prepare_inputs([nii(tmp_path, "a")] * 2, b, ch)


def test_a_refused_request_leaves_no_temporary_files(tmp_path, isles, monkeypatch):
    import tempfile
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    b, ch = isles
    with pytest.raises(InputError):
        prepare_inputs([b"x", b"y"], b, ch)
    assert not list(tmp_path.glob("nnunet-resenc-*"))
