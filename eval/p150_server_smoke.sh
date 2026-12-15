#!/usr/bin/env bash
# Serve one profile on the p150 with uvicorn, run smoke_test.py and the warm served-latency bench against it, then
# stop it with SIGTERM. Run under the card lock from the repo root with the tt-metal python_env active:
#   flock ~/.p150.lock bash eval/p150_server_smoke.sh accurate
# Evidence: packaging/evidence/p150/server/<profile>.{smoke.json,smoke.txt,served.json,log}
set -u
PROFILE=${1:-accurate}
PORT=${PORT:-20417}
DATA=${NNUNET_RESENC_DATA:-$HOME/data/nnunet-resenc-p150}
OUT=packaging/evidence/p150/server
mkdir -p "$OUT"
export PYTHONPATH=code NNUNET_RESENC_PROFILE=$PROFILE NNUNET_RESENC_WEIGHTS_DIR=$DATA/weights TT_DISPATCH_CORE_TYPE=worker
python -m uvicorn --host 127.0.0.1 --port "$PORT" --lifespan on tt_nnunet_resenc.server.app:app > "$OUT/$PROFILE.log" 2>&1 &
S=$!
python code/tt_nnunet_resenc/server/smoke_test.py --url "http://127.0.0.1:$PORT" --wait 900 --pid $S \
  --expect-backend tt --profile "$PROFILE" --out "$OUT/$PROFILE.smoke.json" > "$OUT/$PROFILE.smoke.txt" 2>&1
R=$?
if [ $R -eq 0 ]; then
  python eval/served_bench.py --url "http://127.0.0.1:$PORT" --images "$DATA/raw/Task09_Spleen/imagesTr/spleen_17.nii.gz" \
    --variant msd-spleen --warm 1 --iters 3 --out "$OUT/$PROFILE.served.spleen_17.json" >> "$OUT/$PROFILE.smoke.txt" 2>&1
  python eval/served_bench.py --url "http://127.0.0.1:$PORT" --images code/tt_nnunet_resenc/samples/msd_spleen_10_crop.nii.gz \
    --variant msd-spleen --warm 1 --iters 5 --out "$OUT/$PROFILE.served.sample.json" >> "$OUT/$PROFILE.smoke.txt" 2>&1
fi
kill -TERM $S; wait $S
echo "smoke exit $R, server exit $?" >> "$OUT/$PROFILE.smoke.txt"
cat "$OUT/$PROFILE.smoke.txt"
exit $R
