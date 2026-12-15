import torch

from tt_nnunet_resenc.stages import central_tile, compare


def test_central_tile_is_the_middle_window():
    vol = torch.arange(1 * 10 * 12 * 16, dtype=torch.float32).reshape(1, 10, 12, 16)
    tile = central_tile(vol, [4, 4, 8])
    assert tile.shape == (1, 1, 4, 4, 8)
    first = int(tile[0, 0, 0, 0, 0])
    start = (first // (12 * 16), first // 16 % 12, first % 16)
    for s, p, n in zip(start, (4, 4, 8), (10, 12, 16)):
        assert abs(s + p / 2 - n / 2) <= p / 4, (start, "tile centre more than half a step from the volume centre")


def test_compare_reports_the_worst_stage_and_argmax():
    ref = {"enc0": torch.randn(1, 4, 8, 8, 8), "logits": torch.randn(1, 3, 8, 8, 8)}
    same = compare(ref, {k: v.clone() for k, v in ref.items()})
    assert same["min_stage_pcc"] > 0.999999 and same["argmax_agreement"] == 1.0
    noisy = compare(ref, {"enc0": ref["enc0"], "logits": torch.randn(1, 3, 8, 8, 8)})
    assert noisy["min_stage_pcc"] < 0.5 and noisy["argmax_agreement"] < 0.6


def test_kernel_flip_controls_mirror_enc1_or_every_kernel():
    from dynamic_network_architectures.architectures.unet import ResidualEncoderUNet

    from tt_nnunet_resenc.stages import kernel_flipped
    net = ResidualEncoderUNet(1, 3, (4, 8, 16), torch.nn.Conv3d, 3, (1, 2, 2), (1, 1, 1), 2, (1, 1),
                              conv_bias=True, norm_op=torch.nn.InstanceNorm3d, nonlin=torch.nn.LeakyReLU)

    def flipped(bad):
        return {n for n, p in bad.named_parameters() if not torch.equal(p, dict(net.named_parameters())[n])}

    spatial = {n + ".weight" for n, m in net.named_modules() if isinstance(m, torch.nn.Conv3d) and m.kernel_size[-1] > 1}
    enc1 = flipped(kernel_flipped(net))
    assert enc1 and enc1 <= spatial and all(n.startswith("encoder.stages.1.") for n in enc1)
    assert flipped(kernel_flipped(net, whole=True)) == spatial
