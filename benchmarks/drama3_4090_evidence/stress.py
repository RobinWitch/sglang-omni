"""Repeatedly compare one-row CUDA graph draws across all routed experts."""

import argparse
import json
from pathlib import Path
import time

import torch

from tune import load_shard, get_context, get_parallel, configs, fused_experts_impl
from sglang_omni.models.fishaudio_drama3 import moe_configs


@torch.inference_mode()
def main(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    get_context().override_server_args().install()
    get_parallel().override_permanently(tp_group=None)
    original = configs.get_moe_configs
    moe_configs.install_tuned_moe_configs()
    candidate = configs.get_moe_configs
    assert candidate is not original
    router, (w1, w2, s1, s2) = load_shard(args.rank)
    width = 32
    state = torch.empty(width, 1, 2048, device="cuda", dtype=torch.bfloat16)
    bad = torch.zeros((), dtype=torch.int64, device="cuda")
    visited = torch.zeros(256, dtype=torch.int64, device="cuda")

    def step():
        state.normal_()
        logits = torch.nn.functional.linear(state, router).float()
        if args.routes == "uniform":
            logits.normal_()
        scores, indices = logits.topk(8, dim=-1)
        probabilities = scores.softmax(dim=-1)
        visited.scatter_add_(0, indices.flatten(), torch.ones_like(indices.flatten()))
        indices = indices.int()

        def bundle(lookup):
            configs.get_moe_configs = lookup
            return torch.stack(
                [
                    fused_experts_impl(
                        x,
                        w1,
                        w2,
                        p,
                        ids,
                        use_fp8_w8a8=True,
                        w1_scale=s1,
                        w2_scale=s2,
                        block_shape=[128, 128],
                    )
                    for x, p, ids in zip(state, probabilities, indices)
                ]
            )

        baseline = bundle(original)
        tuned = bundle(candidate)
        mismatch = (
            baseline.view(torch.int16) != tuned.view(torch.int16)
        ) | ~torch.isfinite(tuned)
        bad.add_(mismatch.sum())

    with torch.cuda.stream(torch.cuda.Stream()):
        for _ in range(3):
            step()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            step()
        torch.cuda.synchronize()
        bad.zero_()
        visited.zero_()
        t0 = time.monotonic()
        for repeat in range(args.replays):
            graph.replay()
            if repeat % 4096 == 0:
                assert bad.item() == 0
                print(
                    "checked",
                    (repeat + 1) * width,
                    round(time.monotonic() - t0, 2),
                    flush=True,
                )
        torch.cuda.synchronize()
        result = dict(
            seed=args.seed,
            rank=args.rank,
            steps=width * args.replays,
            experts=int((visited > 0).sum().item()),
            bf16_values=width * args.replays * 2048,
            differences=int(bad.item()),
            routes=args.routes,
        )
        print(result, flush=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        assert not result["differences"] and result["experts"] == 256


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--seed", type=int, default=5172)
    parser.add_argument("--routes", choices=["uniform", "router"], required=True)
    parser.add_argument("--replays", type=int, default=65536)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
