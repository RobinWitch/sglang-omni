"""Benchmark the TP2 shard of Drama 3 layer 0 on a single Ada GPU."""

import argparse
import os
import json
import random
import statistics
from pathlib import Path

import torch
import triton
from safetensors import safe_open
from sglang.srt.layers.moe.moe_runner.triton_utils import (
    fused_moe_triton_config as configs,
)
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts_impl
from sglang.srt.runtime_context import get_context, get_parallel


def load_shard(rank):
    checkpoint = Path(os.environ["WEIGHTS"]) / "model-00001-of-00015.safetensors"
    with safe_open(checkpoint, framework="pt", device="cpu") as tensors:
        router = tensors.get_tensor(
            "model.language_model.layers.0.mlp.gate.weight"
        ).cuda()
        pairs = []
        for suffix, width in [("weight", 256), ("weight_scale_inv", 2)]:
            up, down = [], []
            part = slice(rank * width, (rank + 1) * width)
            for expert in range(256):
                prefix = f"model.language_model.layers.0.mlp.experts.{expert}."
                gate = tensors.get_tensor(prefix + "gate_proj." + suffix)
                value = tensors.get_tensor(prefix + "up_proj." + suffix)
                up.append(torch.cat([gate[part], value[part]], dim=0))
                down.append(tensors.get_tensor(prefix + "down_proj." + suffix)[:, part])
            pairs.extend([torch.stack(up).cuda(), torch.stack(down).cuda()])
    return router, pairs


def inputs(router, rows, count):
    states = torch.randn(count, rows, 2048, dtype=torch.bfloat16, device="cuda")
    scores = torch.nn.functional.linear(states, router).float()
    weights, indices = scores.topk(8, dim=-1)
    return list(zip(states, weights.softmax(dim=-1), indices.int()))


def tile(m, n, group, warps, stages):
    return dict(
        BLOCK_SIZE_M=m,
        BLOCK_SIZE_N=n,
        BLOCK_SIZE_K=128,
        GROUP_SIZE_M=group,
        num_warps=warps,
        num_stages=stages,
    )


def select(rows, trials):
    up, down = trials
    configs.get_moe_configs = lambda *args, down_moe=False, **kwargs: {
        rows: down if down_moe else up
    }


def measure(trials, batches, weights, reference, repeats):
    rows = batches[0][0].shape[0]
    select(rows, trials)
    w1, w2, s1, s2 = weights

    def run(batch):
        x, probabilities, ids = batch
        return fused_experts_impl(
            x,
            w1,
            w2,
            probabilities,
            ids,
            use_fp8_w8a8=True,
            w1_scale=s1,
            w2_scale=s2,
            block_shape=[128, 128],
        )

    for _ in range(3):
        run(batches[0])
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        outputs = [run(batch) for batch in batches]
    graph.replay()
    if reference is None:
        reference = torch.stack(outputs)
        assert reference.isfinite().all() and reference.abs().max() > 0
    if not torch.equal(
        torch.stack(outputs).view(torch.int16), reference.view(torch.int16)
    ):
        print("MISMATCH", rows, trials, flush=True)
        return None, reference
    for _ in range(4):
        graph.replay()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(repeats + 1)]
    launches = 8 if rows == 1 else 3
    for event in events[:-1]:
        event.record()
        for _ in range(launches):
            graph.replay()
    events[-1].record()
    events[-1].synchronize()
    times = [
        a.elapsed_time(b) * 1000 / len(batches) / launches
        for a, b in zip(events, events[1:])
    ]
    return round(statistics.median(times), 3), reference


def sweep(rows, batches, weights, default):
    choices = [(default, default)]
    for m in [16, 32] if rows <= 256 else [16, 32, 64]:
        for n, warps in [(32, 1), (32, 2), (64, 2), (64, 4), (128, 4)]:
            if m == 64 and warps < 4:
                continue
            for stages in [2, 3, 4]:
                if (m + n) * 128 * stages > 96000:
                    continue
                candidate = tile(m, n, 1, warps, stages)
                choices.append((candidate, candidate))
    _, reference = measure(choices[0], batches, weights, None, 7)
    results = []

    def trial(pair, repeats=7):
        try:
            duration, _ = measure(pair, batches, weights, reference, repeats)
        except triton.runtime.errors.OutOfResources:
            return
        if duration is not None:
            results.append((duration, *pair))

    for pair in choices:
        trial(pair)
    print("initial", rows, results[0], min(results, key=lambda x: x[0]), flush=True)
    for side in range(2):
        best = min(results, key=lambda x: x[0])
        m = best[1]["BLOCK_SIZE_M"]
        for candidate, _ in choices:
            if candidate["BLOCK_SIZE_M"] == m:
                pair = list(best[1:])
                pair[side] = candidate
                trial(tuple(pair))
    best = min(results, key=lambda x: x[0])
    for group in [4, 16, 32, 64]:
        trial(tuple(dict(item, GROUP_SIZE_M=group) for item in best[1:]))
    shortlist = [choices[0]]
    for _, up, down in sorted(results, key=lambda x: x[0]):
        if (up, down) not in shortlist:
            shortlist.append((up, down))
        if len(shortlist) == 5:
            break
    timings = [[] for _ in shortlist]
    for _ in range(4):
        for index in random.sample(range(len(shortlist)), len(shortlist)):
            duration, _ = measure(shortlist[index], batches, weights, reference, 9)
            assert duration is not None
            timings[index].append(duration)
    medians = list(map(statistics.median, timings))
    winner = min(range(len(medians)), key=medians.__getitem__)
    result = dict(
        rows=rows,
        default_us=medians[0],
        tuned_us=medians[winner],
        up=shortlist[winner][0],
        down=shortlist[winner][1],
        n_valid=len(results),
        timings=timings,
        candidates=shortlist,
    )
    print("selected", rows, medians, shortlist[winner], flush=True)
    return result


@torch.inference_mode()
def main(args):
    torch.manual_seed(687 + args.rank)
    random.seed(619)
    torch.set_num_threads(3)
    print(
        torch.cuda.get_device_name(), torch.__version__, triton.__version__, flush=True
    )
    assert torch.cuda.get_device_name() == "NVIDIA GeForce RTX 4090"
    assert triton.__version__ == "3.8.0"
    get_context().override_server_args().install()
    get_parallel().override_permanently(tp_group=None)
    default = configs.get_default_config(
        1, 256, 256, 2048, 8, "fp8_w8a8", False, [128, 128]
    )
    router, weights = load_shard(args.rank)
    print("shard", args.rank, [tuple(w.shape) for w in weights], default, flush=True)
    results = {}
    with torch.cuda.stream(torch.cuda.Stream()):
        for rows in args.rows:
            batches = inputs(router, rows, 16 if rows == 1 else 3)
            results[rows] = sweep(rows, batches, weights, default)
            args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, nargs="+", default=[1, 512, 256, 1024])
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args())
