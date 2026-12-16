"""Check that PyTorch can use the GPU. Exits with code 1 if it cannot."""

import sys

import torch


def main() -> int:
    print(f"torch version      : {torch.__version__}")
    print(f"torch.version.cuda : {torch.version.cuda}")

    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available to PyTorch.", file=sys.stderr)
        return 1

    props = torch.cuda.get_device_properties(0)
    print(f"GPU name           : {props.name}")
    print(f"VRAM               : {props.total_memory / 1024**3:.2f} GiB")

    # Integer-valued floats so the CPU and GPU results must match closely
    generator = torch.Generator().manual_seed(0)
    a = torch.randint(-4, 5, (2048, 2048), generator=generator).float()
    b = torch.randint(-4, 5, (2048, 2048), generator=generator).float()

    torch.cuda.reset_peak_memory_stats()
    result = a.cuda() @ b.cuda()
    torch.cuda.synchronize()

    print(f"result device      : {result.device}")
    print(f"peak GPU memory    : {torch.cuda.max_memory_allocated() / 1024**2:.1f} MiB")
    if not torch.allclose(result.cpu(), a @ b):
        print("ERROR: GPU matrix product differs from the CPU result.", file=sys.stderr)
        return 1
    print("Matrix multiplication on GPU: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
