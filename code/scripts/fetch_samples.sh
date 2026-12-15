#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Download the public volumes of the card's gate and held-out splits and check every case file's sha256 against
# code/tt_nnunet_resenc/eval_cases.json. The shipped sample in code/tt_nnunet_resenc/samples/ needs no download.
#
#   bash code/scripts/fetch_samples.sh             # into ${NNUNET_RESENC_DATA:-$HOME/data/nnunet-resenc-p150}/raw
#
# Sources (each checked by md5 before it is unpacked, except the MSD tar, whose case files are checked by sha256):
#   MSD Task09_Spleen     CC-BY-SA-4.0  https://msd-for-monai.s3-us-west-2.amazonaws.com/Task09_Spleen.tar (1.5 GB)
#   ISLES 2022            CC-BY-4.0 plus the ISLES'22 data usage policy (redistribution needs the team's written agreement), Zenodo 7153326 (1.7 GB)
#   SPIDER lumbar spine   CC-BY-4.0, Zenodo 10159290 (images 3.7 GB; the .mha cases are converted to .nii.gz)
# Downloading ISLES 2022 means accepting its terms (the LICENSE file inside the zip). The SPIDER .nii.gz checksums were
# written with SimpleITK 2.5.6; another SimpleITK may compress the same voxels to different bytes and report FAIL.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
RAW="${NNUNET_RESENC_DATA:-$HOME/data/nnunet-resenc-p150}/raw"
mkdir -p "$RAW"
cd "$RAW"
md5() { if command -v md5sum >/dev/null; then md5sum "$1" | cut -d' ' -f1; else md5 -q "$1"; fi; }
sha() { if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }
get() {  # get URL FILE MD5 (MD5 may be empty)
  [ -f "$2" ] && { [ -z "$3" ] || [ "$(md5 "$2")" = "$3" ]; } && return 0
  curl -sSL -C - -o "$2" "$1"
  [ -z "$3" ] || [ "$(md5 "$2")" = "$3" ] || { echo "FAIL $2 md5"; rm -f "$2"; return 1; }
}
[ -d Task09_Spleen ] || { get https://msd-for-monai.s3-us-west-2.amazonaws.com/Task09_Spleen.tar Task09_Spleen.tar "" && tar xf Task09_Spleen.tar && rm Task09_Spleen.tar; }
[ -d ISLES-2022 ] || { get https://zenodo.org/api/records/7153326/files/ISLES-2022.zip/content ISLES-2022.zip 302ee280373cdd5c190ab763d72a7a50 && mkdir -p ISLES-2022 && (cd ISLES-2022 && unzip -q ../ISLES-2022.zip); }
[ -d spider/images ] || { get https://zenodo.org/api/records/10159290/files/images.zip/content spider_images.zip 7a9fa44aac0c72e2937bdef62cff88db && mkdir -p spider && (cd spider && unzip -q ../spider_images.zip); }
# SPIDER ships .mha: convert each listed case to .nii.gz with SimpleITK (voxels and geometry unchanged)
python3 - "$HERE/../tt_nnunet_resenc/eval_cases.json" "$RAW" <<'PY'
import json, sys
from pathlib import Path
import SimpleITK as sitk
raw = Path(sys.argv[2])
for c in json.load(open(sys.argv[1])):
    for f in c["files"]:
        if c["variant"] == "spider" and not (raw.parent / f).is_file():
            (raw.parent / f).parent.mkdir(parents=True, exist_ok=True)
            sitk.WriteImage(sitk.ReadImage(str(raw / "spider" / "images" / (Path(f).name[:-7] + ".mha"))), str(raw.parent / f), useCompression=True)
PY
fail=0
while read -r rel want; do
  got="$(sha "$(dirname "$RAW")/$rel" 2>/dev/null || true)"
  if [ "$got" = "$want" ]; then echo "ok   $rel"; else echo "FAIL $rel"; fail=1; fi
done < <(python3 -c "import json,sys; [print(f, s) for c in json.load(open(sys.argv[1])) for f, s in c['files'].items()]" "$HERE/../tt_nnunet_resenc/eval_cases.json")
exit $fail
