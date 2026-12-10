import json
from pathlib import Path
import torch
from tune import (
    load_shard,
    inputs,
    get_context,
    get_parallel,
    configs,
    fused_experts_impl,
)
from sglang_omni.models.fishaudio_drama3 import moe_configs


@torch.inference_mode()
def probe():
    torch.set_num_threads(2)
    torch.manual_seed(76)
    get_context().override_server_args().install()
    get_parallel().override_permanently(tp_group=None)
    orig = configs.get_moe_configs
    moe_configs.install_tuned_moe_configs()
    new = configs.get_moe_configs
    assert new is not orig
    results = []
    for rank in (0, 1):
        router, (w1, w2, s1, s2) = load_shard(rank)
        for m in (1, 2, 3, 4, 8, 15, 16, 17, 64, 223):
            count = 32 if m == 1 else 2
            samples = inputs(router, m, count)
            if m == 1:
                for k, (x, p, ids) in enumerate(samples):
                    ids.copy_(
                        torch.arange(
                            k * 8, k * 8 + 8, dtype=torch.int32, device="cuda"
                        ).view(1, 8)
                    )
            x, p, ids = samples[0]
            samples.append((x, p, ids[:1].expand_as(ids).contiguous()))

            def run(fn):
                configs.get_moe_configs = fn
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
                        for x, p, ids in samples
                    ]
                )

            a = run(orig)
            b = run(new)
            torch.cuda.synchronize()
            assert (
                a.isfinite().all()
                and a.abs().max() > 0
                and torch.equal(a.view(torch.int16), b.view(torch.int16))
            ), (rank, m)
            results.append(
                dict(rank=rank, rows=m, samples=len(samples), equal_elements=a.numel())
            )
            print(results[-1], flush=True)
    Path(__file__).with_name("probe_moe.json").write_text(
        json.dumps(results, indent=2) + "\n"
    )


probe()
