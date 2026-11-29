import time

from huggingface_hub import snapshot_download

for r in ['beaver-7b-v2.0-cost', 'beaver-7b-v3.0-cost', 'beaver-7b-v1.0', 'beaver-7b-v2.0', 'beaver-7b-v3.0']:
    t = time.time()
    snapshot_download('PKU-Alignment/' + r, max_workers=8,
                      ignore_patterns=['*.bin', '*.pt', '*.h5', '*.msgpack', '*.onnx'])
    print(f'{r} done in {(time.time() - t) / 60:.1f} min', flush=True)
