# nnU-Net ResEnc on Tenstorrent p150a: performance

Measured on one p150a in the test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`).
Each cell is read from the evidence file named under its table.

Warm: median of 10 tile calls (20 for `isles2022`) and of 3 whole calls (5 for `isles2022`) after one
warm-up call. Tile I/O on the device, the default, unless stated. The evidence records p50 and p99; it does
not record a p90. The card was shared with other jobs (the host load log is not in this release).

## conv3d output blocks from a p150a sweep (tt-med-common 0.4.1, 2026-12-19)

The engine picks each conv3d's output block (T x H x W voxels per matmul) from a sweep of every conv of this network on the p150a (`tools/conv3d_sweep.py` in tt-med-common) instead of a fixed 64-voxel block. Channel blocks, and so the reduction order, are unchanged; the sha256 of every device output of both profiles is unchanged on the p150a (recorded on the change before its commit; the records are not in this release). `msd-spleen`, spleen_17 CT. The A/B rows ran back to back, one whole call each. CPU jobs of other sessions ran beside these runs, so the host-bound whole-call times are not comparable with the tables below; the device times are.

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Tile forward on the device, 64-voxel blocks, A/B run (p50, N=10) | 527.0 | 535.0 | ms |
| Tile forward on the device, swept blocks, same A/B run (p50, N=10) | 446.6 | 457.8 | ms |
| Tile forward on the device, committed tree (p50, N=10) | 447.0 | 457.8 | ms |
| Tile call, committed tree (p50, N=10) | 496.2 | 508.0 | ms |
| Sliding window, all tiles and blending, 64-voxel blocks, A/B run (N=1) | 16019 | 16361 | ms |
| Sliding window, all tiles and blending, swept blocks, same A/B run (N=1) | 13817 | 14146 | ms |
| Whole Python call, committed tree (p50, N=3) | 21637 | 21221 | ms |

Source: [`conv3d_blocks/ab/nn.new.accurate.json`](../packaging/evidence/p150/wavefive-r7-9700x/conv3d_blocks/ab/nn.new.accurate.json), [`conv3d_blocks/ab/nn.new.fast.json`](../packaging/evidence/p150/wavefive-r7-9700x/conv3d_blocks/ab/nn.new.fast.json), [`conv3d_blocks/ab/nn.old.accurate.json`](../packaging/evidence/p150/wavefive-r7-9700x/conv3d_blocks/ab/nn.old.accurate.json), [`conv3d_blocks/ab/nn.old.fast.json`](../packaging/evidence/p150/wavefive-r7-9700x/conv3d_blocks/ab/nn.old.fast.json), [`speed/conv3d_blocks/msd-spleen.spleen_17.accurate.device_io.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/conv3d_blocks/msd-spleen.spleen_17.accurate.device_io.json), [`speed/conv3d_blocks/msd-spleen.spleen_17.fast.device_io.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/conv3d_blocks/msd-spleen.spleen_17.fast.device_io.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/nnunet-resenc-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

## `msd-spleen`, spleen_17 CT (27 tiles of 80 x 256 x 256), 64-voxel conv3d blocks (2026-12-10)

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Tile forward on the device (p50, N=10) | 527.0 | 535.2 | ms |
| Tile call (p50, N=10) | 572.5 | 580.6 | ms |
| Sliding window, all tiles and blending (p50, N=3) | 15906 | 16139 | ms |
| nnU-Net preprocessing on the host (p50, N=3) | 1757 | 1754 | ms |
| nnU-Net export on the host (p50, N=3) | 3460 | 3430 | ms |
| Whole Python call (p50, N=3) | 21397 | 21611 | ms |
| Served `POST /predict`, client wall (p50, N=3) | 21625 | 21827 | ms |

Source: [`server/accurate.served.spleen_17.json`](../packaging/evidence/p150/wavefive-r7-9700x/server/accurate.served.spleen_17.json), [`server/fast.served.spleen_17.json`](../packaging/evidence/p150/wavefive-r7-9700x/server/fast.served.spleen_17.json), [`speed/msd-spleen.spleen_17.accurate.device_io.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/msd-spleen.spleen_17.accurate.device_io.json), [`speed/msd-spleen.spleen_17.fast.device_io.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/msd-spleen.spleen_17.fast.device_io.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/nnunet-resenc-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

## `msd-spleen`, tile I/O on the host (`NNUNET_RESENC_TILE_IO=host`), for comparison, 64-voxel conv3d blocks (2026-12-10)

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Tile call (p50, N=10) | 887.9 | 896.1 | ms |
| Tile call, trace replay (p50, N=10) | not measured | 911.0 | ms |
| Whole Python call (p50, N=3) | 29967 | 30146 | ms |

Source: [`speed/msd-spleen.spleen_17.accurate.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/msd-spleen.spleen_17.accurate.json), [`speed/msd-spleen.spleen_17.accurate.trace.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/msd-spleen.spleen_17.accurate.trace.json), [`speed/msd-spleen.spleen_17.fast.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/msd-spleen.spleen_17.fast.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/nnunet-resenc-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

## Other checkpoints (`accurate` only), 64-voxel conv3d blocks (2026-12-10)

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| `spider` SPIDER_1_t2, tile forward on the device, 80 x 256 x 320 (p50, N=10) | not measured | 583.9 | ms |
| `spider` SPIDER_1_t2, export on the host (p50, N=3) | not measured | 20803 | ms |
| `spider` SPIDER_1_t2, whole Python call, 36 tiles (p50, N=3) | not measured | 55586 | ms |
| `isles2022` strokecase0001, tile forward on the device, 80 x 96 x 80 (p50, N=20) | not measured | 60.4 | ms |
| `isles2022` strokecase0001, whole Python call, 1 tile (p50, N=5) | not measured | 128 | ms |

Source: [`speed/isles2022.strokecase0001.accurate.device_io.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/isles2022.strokecase0001.accurate.device_io.json), [`speed/spider.SPIDER_1_t2.accurate.device_io.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/spider.SPIDER_1_t2.accurate.device_io.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/nnunet-resenc-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

## Notes

- `code/scripts/bench.py` measured every row except the served `POST /predict` rows, which `eval/served_bench.py` measured against a running server. The console logs are not in this release.
- In this release `bench.py` stops with `FileNotFoundError`, also with `--images`: it reads `code/tt_nnunet_resenc/samples/sample.reference.json`, which is not shipped.
- Both profiles keep bf16 activations and bf16 conv3d weights with fp32 accumulation; `fast` runs HiFi2 matmuls, `accurate` (the default) HiFi4. InstanceNorm runs as one fused kernel with fp32 statistics in both profiles (scale and shift held in bf16 on `fast`, fp32 on `accurate`).
- Tile I/O on the device moves only the real channels across PCIe and pads and re-lays them out on the device. Trace replay of the tile forward stays off: it did not make the tile call faster.
