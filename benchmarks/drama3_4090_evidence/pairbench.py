"""Check the TP2 Drama 3 kernel on real layer-0 weights from both ranks."""

import json
import random
import statistics
import torch
from tune import configs, get_context, get_parallel, inputs, load_shard, measure, tile
from pathlib import Path


@torch.inference_mode()
def check():
    torch.manual_seed(1704)
    random.seed(277)
    torch.set_num_threads(3)
    get_context().override_server_args().install()
    get_parallel().override_permanently(tp_group=None)
    baseline = configs.get_default_config(
        1, 256, 256, 2048, 8, "fp8_w8a8", False, [128, 128]
    )
    profile = (tile(16, 32, 1, 2, 4), tile(16, 32, 1, 2, 2))
    pairs = [(baseline, baseline), profile]
    records = []
    for rank in [0, 1]:
        router, weights = load_shard(rank)
        for count in [
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            10,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            24,
            32,
        ]:
            samples = inputs(router, count, 24 if count <= 4 else 12)
            _, ref = measure(pairs[0], samples, weights, None, 3)
            timings = [[], []]
            for i in [0, 1, 1, 0, 1, 0, 0, 1]:
                latency, _ = measure(pairs[i], samples, weights, ref, 9)
                assert latency is not None
                timings[i].append(latency)
            medians = list(map(statistics.median, timings))
            records.append(
                dict(
                    rank=rank,
                    rows=count,
                    default_us=medians[0],
                    tuned_us=medians[1],
                    trials=timings,
                    verified_elements=ref.numel(),
                )
            )
            print(
                rank,
                count,
                medians,
                round((1 - medians[1] / medians[0]) * 100, 2),
                flush=True,
            )
            Path(__file__).with_name("pairbench.json").write_text(
                json.dumps(records, indent=2) + "\n"
            )


with torch.cuda.stream(torch.cuda.Stream()):
    check()
