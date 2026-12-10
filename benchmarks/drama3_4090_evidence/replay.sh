#!/usr/bin/env bash
# Run from the evidence directory. Each measured server gets an unused output directory.
set -euo pipefail
cd "$(dirname "$0")"
: "${DATA_ROOT:?Set DATA_ROOT to an absolute private working directory}"
: "${WEIGHTS:?Set WEIGHTS to an absolute Drama 3 checkpoint directory}"
: "${STOCK:?Set STOCK to a clean baseline checkout}"
: "${MOE:?Set MOE to a clean performance checkout}"
: "${RNG:?Set RNG to a clean sampling-fix checkout}"
[[ "$DATA_ROOT" = /* && "$WEIGHTS" = /* ]]
export DATA_ROOT WEIGHTS
export SOURCE="$STOCK"
pair=${PAIR:-0,3}
control_pair=${CONTROL_PAIR:-2,1}
scorer=${SCORER:-1}
out="$DATA_ROOT/results"

verify_checkout() {
    [[ "$1" = /* ]]
    test "$(git -C "$1" rev-parse HEAD)" = "$2"
    git -C "$1" diff --quiet HEAD
}
verify_checkout "$STOCK" a955291024d54b6efae0e3679e37a635ab8f1a22
verify_checkout "$MOE" bad37ad9949ac56e5330bbecbcd3c4649f6be66c
verify_checkout "$RNG" 780eb69f29abbafd8ba1c6eca36e985b5a0a160d
checksum_file="$PWD/weights.sha256"
(cd "$WEIGHTS" && sha256sum --check "$checksum_file")
test -f "$DATA_ROOT/assets/seed/meta.lst"
mkdir -p "$out"
unset ASYNC_DECODE COUNT
SOURCE="$STOCK" bash run.sh generate A1 "$pair" 18094
SOURCE="$MOE"   bash run.sh generate B2 "$pair" 18094
SOURCE="$MOE"   COUNT=128 bash run.sh generate B3 "$pair" 18094
SOURCE="$STOCK" COUNT=128 bash run.sh generate A3 "$pair" 18094

SOURCE="$STOCK" COUNT=48 bash run.sh generate rng_sync "$control_pair" 18095
SOURCE="$STOCK" COUNT=48 ASYNC_DECODE=1 bash run.sh generate async_base "$control_pair" 18095
SOURCE="$RNG"   COUNT=48 ASYNC_DECODE=1 bash run.sh generate async_fix "$control_pair" 18095
python compare_async.py --root "$DATA_ROOT" --output "$out/async-pcm.json"
SOURCE="$RNG" ASYNC_DECODE=1 bash run.sh generate rng_full "$control_pair" 18095

for tag in A1 B2 B3 A3 rng_full; do
    count=1088
    if [[ $tag == B3 || $tag == A3 ]]; then count=128; fi
    COUNT=$count bash run.sh wer "$tag" "$scorer" 18096
    COUNT=$count bash run.sh sim "$tag" "$scorer" 18096
done
python summarize.py --root "$DATA_ROOT" --output "$out" --include-async
python summarize.py --output "$out" --include-async
