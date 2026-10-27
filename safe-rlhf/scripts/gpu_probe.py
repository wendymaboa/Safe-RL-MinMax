"""Is this node's GPU usable with our stack? One probe, one summary line. No models, no data.

Checks, per visible GPU: torch sees it, compute capability is in torch's arch list,
fp16/bf16 matmuls run and give finite results (rough TFLOPS), and ~85% of the card's
memory can actually be allocated. Appends one CSV line per node to --summary.

    python scripts/gpu_probe.py --summary output/gpu_probe/summary.csv
"""

from __future__ import annotations

import argparse
import os
import socket
import time

import torch


def matmul_tflops(device: torch.device, dtype: torch.dtype, n: int = 4096, reps: int = 10) -> float:
    a = torch.randn(n, n, device=device, dtype=dtype)
    b = torch.randn(n, n, device=device, dtype=dtype)
    (a @ b).sum().item()                                   # warm-up
    torch.cuda.synchronize(device)
    t = time.time()
    for _ in range(reps):
        c = a @ b
    torch.cuda.synchronize(device)
    if not torch.isfinite(c.float()).all():
        raise RuntimeError('non-finite matmul result')
    return 2 * n ** 3 * reps / (time.time() - t) / 1e12


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--summary', required=True)
    args = p.parse_args()
    node = socket.gethostname().split('.')[0]
    print(f'node {node}  torch {torch.__version__}  cuda build {torch.version.cuda}')
    print(f'torch arch list: {torch.cuda.get_arch_list()}')

    rows, verdict = [], 'USABLE'
    if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
        verdict = 'NO_CUDA'
        rows.append((node, -1, 'n/a', 0, 'n/a', False, 'n/a', 'n/a', False, 'torch.cuda unavailable'))
    for i in range(torch.cuda.device_count()):
        dev = torch.device('cuda', i)
        note = ''
        try:
            props = torch.cuda.get_device_properties(i)
            cc = f'{props.major}.{props.minor}'
            mem_gb = props.total_memory / 2**30
            in_arch = f'sm_{props.major}{props.minor}' in torch.cuda.get_arch_list()
            fp16 = matmul_tflops(dev, torch.float16)
            bf16 = matmul_tflops(dev, torch.bfloat16)
            try:                                           # can we really use most of the memory?
                x = torch.empty(int(props.total_memory * 0.85), dtype=torch.uint8, device=dev)
                x.fill_(1)
                torch.cuda.synchronize(dev)
                alloc_ok = True
                del x
                torch.cuda.empty_cache()
            except RuntimeError as exc:
                alloc_ok, note = False, f'alloc failed: {str(exc)[:60]}'
            ok = in_arch and alloc_ok
            rows.append((node, i, props.name, round(mem_gb, 1), cc, in_arch, f'{fp16:.1f}', f'{bf16:.1f}', alloc_ok, note))
        except Exception as exc:                           # noqa: BLE001  any failure = not usable
            ok = False
            rows.append((node, i, 'error', 0, 'n/a', False, 'n/a', 'n/a', False, str(exc)[:80].replace(',', ';')))
        if not ok:
            verdict = 'NOT_USABLE'

    header = 'node,gpu,name,mem_GiB,compute_cap,in_torch_arch,fp16_TFLOPS,bf16_TFLOPS,alloc_85pct_ok,note,node_verdict,date'
    os.makedirs(os.path.dirname(args.summary), exist_ok=True)
    new = not os.path.exists(args.summary)
    with open(args.summary, 'a', encoding='utf-8') as fh:
        if new:
            fh.write(header + '\n')
        for r in rows:
            fh.write(','.join(str(v) for v in r) + f',{verdict},{time.strftime("%Y-%m-%d %H:%M")}\n')
    print(header)
    for r in rows:
        print(','.join(str(v) for v in r) + f',{verdict}')


if __name__ == '__main__':
    main()
