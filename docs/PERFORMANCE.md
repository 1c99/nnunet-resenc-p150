# nnU-Net ResEnc on Tenstorrent p150a: performance

Measured on one p150a in the WAVEFIVE test PC (AMD Ryzen 7 9700X, 64 GB DDR5, PCIe Gen5 x16, Ubuntu 24.04.5, tt-metal v0.81.0-rc1 `18b718f8`).
Each cell is read from the evidence file named under its table.

Warm: median of 10 tile calls (20 for `isles2022`) and of 3 whole calls (5 for `isles2022`) after one
warm-up call. Tile I/O on the device, the default, unless stated. The evidence records p50 and p99; it does
not record a p90. The card was shared with other jobs (`speed/host_load.txt`).

## `msd-spleen`, spleen_17 CT (27 tiles of 80 x 256 x 256)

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

## `msd-spleen`, tile I/O on the host (`NNUNET_RESENC_TILE_IO=host`), for comparison

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| Tile call (p50, N=10) | 887.9 | 896.1 | ms |
| Tile call, trace replay (p50, N=10) | not measured | 911.0 | ms |
| Whole Python call (p50, N=3) | 29967 | 30146 | ms |

Source: [`speed/msd-spleen.spleen_17.accurate.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/msd-spleen.spleen_17.accurate.json), [`speed/msd-spleen.spleen_17.accurate.trace.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/msd-spleen.spleen_17.accurate.trace.json), [`speed/msd-spleen.spleen_17.fast.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/msd-spleen.spleen_17.fast.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/nnunet-resenc-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

## Other checkpoints (`accurate` only)

| measurement | fast | accurate | unit |
| --- | --- | --- | --- |
| `spider` SPIDER_1_t2, tile forward on the device, 80 x 256 x 320 (p50, N=10) | not measured | 583.9 | ms |
| `spider` SPIDER_1_t2, export on the host (p50, N=3) | not measured | 20803 | ms |
| `spider` SPIDER_1_t2, whole Python call, 36 tiles (p50, N=3) | not measured | 55586 | ms |
| `isles2022` strokecase0001, tile forward on the device, 80 x 96 x 80 (p50, N=20) | not measured | 60.4 | ms |
| `isles2022` strokecase0001, whole Python call, 1 tile (p50, N=5) | not measured | 128 | ms |

Source: [`speed/isles2022.strokecase0001.accurate.device_io.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/isles2022.strokecase0001.accurate.device_io.json), [`speed/spider.SPIDER_1_t2.accurate.device_io.json`](../packaging/evidence/p150/wavefive-r7-9700x/speed/spider.SPIDER_1_t2.accurate.device_io.json) in [`packaging/evidence/p150/wavefive-r7-9700x/`](https://github.com/1c99/nnunet-resenc-p150/tree/main/packaging/evidence/p150/wavefive-r7-9700x/).

## Notes

- `code/scripts/bench.py` measured every row; each `.txt` next to a `.json` is its console log.
- Both profiles keep bf16 activations and bf16 conv3d weights with fp32 accumulation; `fast` runs HiFi2 matmuls, `accurate` (the default) HiFi4. InstanceNorm runs as one fused kernel with fp32 statistics in both profiles (scale and shift held in bf16 on `fast`, fp32 on `accurate`).
- Tile I/O on the device moves only the real channels across PCIe and pads and re-lays them out on the device. Trace replay of the tile forward stays off: it did not make the tile call faster.
