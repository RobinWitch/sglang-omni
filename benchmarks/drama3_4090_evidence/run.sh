#!/usr/bin/env bash
# Reproduce a single fresh-server measurement or score an existing one.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${DATA_ROOT:?Set DATA_ROOT to a directory for local assets and private results}"
: "${SOURCE:?Set SOURCE to an absolute SGLang-Omni checkout path}"
export PYTHONPATH="$SOURCE${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$DATA_ROOT"
cd "$DATA_ROOT"
root=$PWD
mode=${1:?Use prepare, generate, wer or sim}
if [[ "$mode" == prepare ]]; then
    mkdir -p assets/seed
    hf download zhaochenyang20/seed-tts-eval-arrow data/en-00000-of-00001.parquet \
        --repo-type dataset --revision 27f4c1adee83b5b29b7c4b375f6b976324bda308 --local-dir assets/seed
    cp assets/seed/data/en-00000-of-00001.parquet assets/seed/
    python "$here/stage_seed.py"
    hf download Qwen/Qwen3-ASR-1.7B --revision 7278e1e70fe206f11671096ffdd38061171dd6e5 --local-dir assets/asr
    SEEDTTS_SIM_CACHE_DIR="$root/assets/sim" python -m benchmarks.metrics.speaker_similarity_assets --warm-cache
    exit
fi
run=${2:?Run label required}
export CUDA_VISIBLE_DEVICES=${3:?Physical GPU indices required}
port=${4:-18094}
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 MAX_JOBS=6
export HF_HUB_OFFLINE=1 TORCH_CUDA_ARCH_LIST=8.9 PYTHONUNBUFFERED=1
export NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1
export SEEDTTS_SIM_CACHE_DIR="$root/assets/sim"
unset SGLANG_MOE_CONFIG_DIR NCCL_MIN_NCHANNELS
server=
observer=
cleanup() {
    if [[ -n "$observer" ]]; then
        kill -TERM "$observer" 2>/dev/null || true
        wait "$observer" || true
    fi
    if [[ -n "$server" ]]; then
        kill -TERM "$server" 2>/dev/null || true
        wait "$server" || true
        sleep 5
    fi
}
trap cleanup EXIT
if curl -fs --max-time 2 "http://127.0.0.1:$port/v1/models" >/dev/null; then
    echo "Choose an unused port." >&2
    exit 2
fi
case "$mode" in
generate)
    : "${WEIGHTS:?Set WEIGHTS to the absolute path of the original FP8 Drama 3 checkpoint}"
    mkdir "$run"
    python - "$here/tp2.yaml" "$run/server.yaml" "$WEIGHTS" <<'PY'
import json, sys
from pathlib import Path
template, target, weights = sys.argv[1:]
Path(target).write_text(Path(template).read_text().replace("DRAMA_3_CHECKPOINT", json.dumps(weights)))
PY
    git -C "$SOURCE" rev-parse HEAD > "$run/base_commit"
    git -C "$SOURCE" diff HEAD > "$run/applied.patch"
    extra=()
    if [[ "${ASYNC_DECODE:-0}" == 1 ]]; then
        extra=(--tts_engine.factory.enable_async_decode true --tts_engine.factory.async_decode_min_batch_size 1)
    fi
    date +%s.%N > "$run/start"
    sgl-omni serve --model-path "$WEIGHTS" --config "$root/$run/server.yaml" \
        --model-name fishaudio/drama-3 --host 127.0.0.1 --port "$port" "${extra[@]}" >"$run/server.log" 2>&1 &
    server=$!
    args=(--generate-only --use-existing-server --stream --warmup 5 --concurrency 1 --max-new-tokens 1024 --inline-ref-audio)
    ;;
wer)
    sgl-omni serve --model-path "$root/assets/asr" --model-name Qwen/Qwen3-ASR-1.7B \
        --asr.engine.disable_speculative_decoding true --host 127.0.0.1 --port "$port" >"$run/asr.log" 2>&1 &
    server=$!
    args=(--transcribe-only --use-existing-server --asr-model-path Qwen/Qwen3-ASR-1.7B --asr-concurrency 32)
    ;;
sim)
    args=(--similarity-only --device cuda:0)
    ;;
*) echo "Unknown mode $mode" >&2; exit 2 ;;
esac
if [[ -n "$server" ]]; then
    deadline=$((SECONDS + 1200))
    expected=fishaudio/drama-3
    if [[ "$mode" == wer ]]; then expected=Qwen3-ASR; fi
    until curl -fs --max-time 2 "http://127.0.0.1:$port/v1/models" | grep -Fq "$expected"; do
        kill -0 "$server"
        (( SECONDS < deadline )) || exit 3
        sleep 1
    done
fi
if [[ "$mode" == generate ]]; then
    date +%s.%N > "$run/ready"
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=timestamp,index,memory.used,utilization.gpu,temperature.gpu,power.draw,clocks.sm \
        --format=csv,noheader,nounits -lms 500 >"$run/gpu.csv" &
    observer=$!
fi
python -m benchmarks.eval.benchmark_tts_seedtts "${args[@]}" --host 127.0.0.1 --port "$port" \
    --model fishaudio/drama-3 --meta "$root/assets/seed/meta.lst" --lang en --max-samples "${COUNT:-1088}" \
    --output-dir "$root/$run/seedtts" 2>&1 | tee "$run/$mode.log"
date +%s.%N > "$run/$mode-finished"
