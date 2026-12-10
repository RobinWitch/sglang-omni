# Drama 3 on RTX 4090

Raw request measurements, waveform digests and reproduction scripts for two independent changes to [SGLang-Omni](https://github.com/sgl-project/sglang-omni). Each branch starts at the same upstream commit. The timing experiment changes only the fused expert tiles. The async experiment changes only the treatment of a discarded sampling step.

| Checkout | Git commit | Workload |
| --- | --- | --- |
| Stock | `a955291024d54b6efae0e3679e37a635ab8f1a22` | Synchronous reference and unpatched async control |
| MoE | `bad37ad9949ac56e5330bbecbcd3c4649f6be66c` | Small TP2 FP8 expert batches |
| RNG | `780eb69f29abbafd8ba1c6eca36e985b5a0a160d` | Single-slot PyTorch sampler with async lookahead |

## Results

| SeedTTS EN | Audio s/s ↑ | Mean / p95 latency (s) ↓ | p50 / p95 TTFP (s) ↓ | Mean RTF ↓ | Mean after first payload (s) ↓ | Startup (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 · stock, 1,088 | 1.666 | 2.677 / 4.967 | 2.2257 / 3.9519 | 0.6354 | 0.8849 | 272.95 |
| B2 · MoE, 1,088 | 1.719 | 2.594 / 4.874 | 2.1745 / 3.9000 | 0.6165 | 0.8259 | 71.05 |
| B3 · MoE, 128 | 1.561 | 2.539 / 4.873 | 2.2339 / 4.2330 | 0.6959 | 0.7064 | 98.52 |
| A3 · stock, 128 | 1.424 | 2.783 / 5.439 | 2.3893 / 4.6030 | 0.7659 | 0.7554 | 66.98 |

Full-set throughput increased 3.18% and mean completion latency fell 3.10%. The reverse-order subset showed a 9.62% throughput increase. First-payload timing varied more on that subset. Mean time from first payload to completion fell 6.66% on the full set and 6.50% on the subset. These are two paired observations on one host. The 128 rows also occur in the full set.

All four arms had zero failures, zero cap hits and the same sampled peak memory on GPUs 0 and 3 (21,438 / 23,607 MiB, sampled every 500 ms after readiness). Startup was 31.54 s slower for the patch in the reverse-order pair. Shared caches make these fresh-process startup times sensitive to order. Startup deltas do not establish a cold-start gain.

The tables use completion latency from the client, audio throughput in generated seconds per wall second, and time to first **audio payload** (TTFP). Mean RTF is the mean of the per-request real-time factors. After-first-payload time is request latency minus TTFP. It includes streaming and vocoding. WER is computed from corpus edit counts. WavLM similarity is cosine similarity multiplied by 100.

Qwen3-ASR-1.7B corpus WER was 0.8708% and WavLM similarity was 61.8716 in both full runs. All 1,088 pairs had identical 44.1 kHz PCM payloads by SHA-256. In the reverse-order subset all 128 pairs matched, with 0.3660% WER and 59.9432 similarity on both sides. Each arm was scored separately with zero skipped samples.

For the 48-row controls, stock async matched stock sync on 1/48 PCM hashes. The sampling fix matched on 48/48. In a supplementary 1,088-row run on the same two cards as the 48-row controls, all patched async PCM hashes matched the stock synchronous full run on a different card pair. WavLM similarity was 61.8716 for both. Independent ASR passes reported WER of 0.8708% for stock sync and 0.8624% for patched async. The only edit-count difference was one substitution at zero-based row 462, whose WAV files were byte-identical. This is transcription variability and provides no evidence of a quality gain. No throughput comparison is drawn across GPU pairs.

### Check the exported data

Run these commands from the directory containing this file with Python 3.12. No GPU, model or audio is required for these checks.

```bash
python summarize.py --output results --include-async
python check_controls.py results
```

- [Run summaries](results/runs.json) include startup, peak device memory, streaming latency, measured wall time, ASR time, WER and speaker similarity. [Comparison](results/comparison.json) contains relative changes and PCM match counts.
- `results/{A1,B2,B3,A3,rng_full}.jsonl` contain one row per scored request. The row index is zero-based in the pinned English split. PCM digests cover mono, signed 16-bit, 44.1 kHz WAV payloads with headers removed. No reference speech, generated audio, transcripts, model weights, host logs or private paths are included.
- [Async controls](results/async-pcm.json) contain all three hashes per input. [Secondary attempts](results/interrupted-runs.json) include every recorded success, interrupted stream and connection error on the other pair.
- The verifier checks sample counts, token totals, aggregate throughput, mean latency, corpus WER, mean similarity and PCM comparisons. The client rounds exported request timings. The original aggregate values are retained.

## Protocol

The host had four NVIDIA GeForce RTX 4090 cards with 24 GiB each, an Intel Xeon Platinum 8352V CPU, Ubuntu 22.04.4 and driver 580.105.08. The software environment used Python 3.12.13, PyTorch 2.14.1+cu130, SGLang 1.0.0, sglang-kernel 0.4.11, Triton 3.8.0, FlashInfer 0.7.4, Transformers 5.19.0, jiwer 4.0.0 and PyArrow 26.0.1.

One server spanned two GPUs with TP=2, one running request slot, one client request in flight, five warmups and a 1,024-token cap. Every arm used a fresh server, original block-FP8 weights, the same ordered prompts and inline reference audio. We used streaming, CPU FP32 reference encoding, CUDA graphs, the default sampling configuration and no request seed. The protocol adapts the [SeedTTS runbook](https://github.com/sgl-project/sglang-omni/blob/a955291024d54b6efae0e3679e37a635ab8f1a22/docs/developer_reference/tts_bench.md) to interactive single-stream Drama 3. See [tp2.yaml](tp2.yaml) for the full configuration and [run.sh](run.sh) for environment variables and command lines.

1. On physical GPUs 0 and 3, A1 ran stock then B2 ran the MoE change on all 1,088 English rows. B3 ran MoE then A3 ran stock on the first 128 rows. Compare within each pair only. The second pass reverses order and reuses a subset of the first pass.
2. On GPUs 2 and 1 in that order, three fresh servers ran the first 48 rows with identical warmup. The arms were stock sync, stock async and patched async. Both async arms explicitly enabled lookahead from batch size one. The supplementary `rng_full` run used the RNG patch alone on that same pair. Only waveform hashes and quality are compared across pairs.
3. The two GPU pairs shared host memory, filesystem and CPU resources. Some independent generation and evaluation jobs overlapped. Throughput is always per TP2 server. We did not pool traffic or add rates. Fresh processes shared OS, compilation and model caches. Startup is wall time to the first successful `/v1/models` poll at one-second intervals, before client warmup. Cache state varied, so startup differences do not establish an improvement. Peak board memory is sampled with `nvidia-smi` every 500 ms from readiness through generation. Shorter peaks and loading peaks can be missed.
4. The stock benchmark client transcribed each saved set with Qwen3-ASR-1.7B, speculative decoding disabled, ASR concurrency 32, then scored speaker similarity with WavLM on one GPU. Scoring is excluded from TTS throughput. The script uses the full English parquet with SHA-256 `5849b41b49cae996328c06d2c5791717c3bafc369bddfa1ec4f86761bb8bc0ca`, identical to the upstream dataset pin. The model shard and codec checksums are in [weights.sha256](weights.sha256).

### Interrupted attempts and diagnostic limits

After each successful generation job wrote its results, terminating the server produced Gloo peer-disconnect messages during shutdown on both branches and on stock. No measured request was in flight at that point.

Two additional runs on physical GPUs 1 and 2 stopped after a CUDA illegal memory access on tensor-parallel rank 1 (GPU 2). The candidate B1 completed 424 requests and failed 664. Stock A2 completed 11 and failed 1,077. Most failed requests were subsequent connection failures. We report these runs separately because neither produced a complete paired measurement. The failure also occurred without the patch. Its root cause remains unknown. Reversing device order for the sampling tests changes rank placement and cannot establish a fix.

On the same physical GPU 2, a separate rank-1 CUDA graph replay test compared 2,097,152 pairs of single-row expert calls over all 256 experts. All 4,294,967,296 BF16 values matched bit for bit. NVIDIA Compute Sanitizer 13.0 memcheck reported zero kernel memory errors in the isolated projection probe with CUDA API error reporting disabled. With API checks enabled, both the probe and an import-only control reported 43 `cuGetProcAddress_v2` invalid-value errors. These diagnostics cover the isolated kernel only. They cannot rule out a problem elsewhere in serving.

## Reproduce the runs

Use a Linux environment with CUDA 13, the versions above and the runtime dependencies of the stock checkout. Have `git`, `curl`, `hf` and `nvidia-smi` on PATH. Start in this directory and choose new private absolute paths with enough space for the weights and generated speech. Obtain model and evaluation assets under their respective terms. The commands below use the original repositories and pinned revisions.

```bash
export DATA_ROOT=/absolute/path/to/private-runs
export WEIGHTS="$DATA_ROOT/drama-3"
export STOCK="$DATA_ROOT/stock" MOE="$DATA_ROOT/moe" RNG="$DATA_ROOT/rng"
mkdir -p "$DATA_ROOT"
remote=https://github.com/RobinWitch/sglang-omni.git
git clone --filter=blob:none "$remote" "$STOCK"
git clone --filter=blob:none --branch perf/drama3-4090-tp2 "$remote" "$MOE"
git clone --filter=blob:none --branch fix/drama3-lookahead-rng "$remote" "$RNG"
git -C "$STOCK" checkout --detach a955291024d54b6efae0e3679e37a635ab8f1a22
git -C "$MOE" checkout --detach bad37ad9949ac56e5330bbecbcd3c4649f6be66c
git -C "$RNG" checkout --detach 780eb69f29abbafd8ba1c6eca36e985b5a0a160d
python -m pip install -e "$STOCK[fishaudio]" 'pyarrow==26.0.1'
hf download fishaudio/drama-3 --revision 78e5ab79e49aa9a25abe8799eff2c4d73a1c3216 --local-dir "$WEIGHTS"
SOURCE="$STOCK" bash run.sh prepare
bash replay.sh
```

[replay.sh](replay.sh) verifies the three checkouts and all weight digests. It runs the same arms serially and writes results under `$DATA_ROOT/results`. The measured runs used separate launch, measurement and scoring commands so the two device pairs could work concurrently. The replay script packages those steps for another host. Use `PAIR=0,1 CONTROL_PAIR=0,1 SCORER=0 bash replay.sh` on a dedicated two-card machine. Do not reuse a run label in a directory that already holds a generation.

For a single 128-request measurement and scoring run, use a fresh label.

```bash
SOURCE="$MOE" COUNT=128 bash run.sh generate demo 0,3 18094
SOURCE="$STOCK" COUNT=128 bash run.sh wer demo 1 18096
SOURCE="$STOCK" COUNT=128 bash run.sh sim demo 1 18096
```

### Isolated GPU checks

Run these with one idle RTX 4090. The scripts use both TP shards of the actual layer-0 weights and synthetic BF16 states. The sweep explores several configurations. The paired benchmark measures the exact proposed tile, including separate up and down stage counts. Rows above 16 in the forced-tile benchmark are exploratory. Actual dispatch restores the default at row 17.

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2
export PYTHONPATH="$MOE${PYTHONPATH:+:$PYTHONPATH}"
unset SGLANG_MOE_CONFIG_DIR
python tune.py --rank 0 --rows 1 2 4 8 16 32 --out "$DATA_ROOT/grid.json"
python pairbench.py
python probe_moe.py
python stress.py --rank 1 --routes uniform --replays 65536 --output "$DATA_ROOT/graph.json"
```

The recorded outputs are [tuning-grid.json](tuning-grid.json), [kernel-runs.json](kernel-runs.json), [kernel-parity.json](kernel-parity.json) and [graph-parity.json](graph-parity.json). The two middle scripts write `pairbench.json` and `probe_moe.json` next to the scripts. GPU event times are microseconds per fused expert invocation. Only the full client benchmark measures end-to-end serving performance.
