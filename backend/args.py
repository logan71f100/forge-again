import argparse

parser = argparse.ArgumentParser()

parser.add_argument("--gpu-device-id", type=int, default=None, metavar="DEVICE_ID")

fp_group = parser.add_mutually_exclusive_group()
fp_group.add_argument("--all-in-fp32", action="store_true")
fp_group.add_argument("--all-in-fp16", action="store_true")

fpunet_group = parser.add_mutually_exclusive_group()
fpunet_group.add_argument("--unet-in-bf16", action="store_true")
fpunet_group.add_argument("--unet-in-fp16", action="store_true")
fpunet_group.add_argument("--unet-in-fp8-e4m3fn", action="store_true")
fpunet_group.add_argument("--unet-in-fp8-e5m2", action="store_true")

fpvae_group = parser.add_mutually_exclusive_group()
fpvae_group.add_argument("--vae-in-fp16", action="store_true")
fpvae_group.add_argument("--vae-in-fp32", action="store_true")
fpvae_group.add_argument("--vae-in-bf16", action="store_true")

parser.add_argument("--vae-in-cpu", action="store_true")

fpte_group = parser.add_mutually_exclusive_group()
fpte_group.add_argument("--clip-in-fp8-e4m3fn", action="store_true")
fpte_group.add_argument("--clip-in-fp8-e5m2", action="store_true")
fpte_group.add_argument("--clip-in-fp16", action="store_true")
fpte_group.add_argument("--clip-in-fp32", action="store_true")

attn_group = parser.add_mutually_exclusive_group()
attn_group.add_argument("--attention-split", action="store_true")
attn_group.add_argument("--attention-quad", action="store_true")
attn_group.add_argument("--attention-pytorch", action="store_true")

upcast = parser.add_mutually_exclusive_group()
upcast.add_argument("--force-upcast-attention", action="store_true")
upcast.add_argument("--disable-attention-upcast", action="store_true")

parser.add_argument("--disable-xformers", action="store_true")

parser.add_argument("--directml", type=int, nargs="?", metavar="DIRECTML_DEVICE", const=-1)
parser.add_argument("--disable-ipex-hijack", action="store_true")

vram_group = parser.add_mutually_exclusive_group()
vram_group.add_argument("--always-gpu", action="store_true")
vram_group.add_argument("--always-high-vram", action="store_true")
vram_group.add_argument("--always-normal-vram", action="store_true")
vram_group.add_argument("--always-low-vram", action="store_true")
vram_group.add_argument("--always-no-vram", action="store_true")
vram_group.add_argument("--always-cpu", action="store_true")

parser.add_argument("--always-offload-from-vram", action="store_true")
parser.add_argument("--pytorch-deterministic", action="store_true")

parser.add_argument("--cuda-malloc", action="store_true")
parser.add_argument("--debug", action="store_true", help="trace every generation (timings, card memory, decisions): a summary in the console and the full trace in debug-runs/")
parser.add_argument("--cuda-stream", action="store_true")
parser.add_argument("--pin-shared-memory", action="store_true")

# Opt-in NVIDIA performance tuning (all off by default; safe on Ampere/Ada/Hopper).
#   --cudnn-benchmark    lets cuDNN autotune conv algorithms (faster once shapes are
#                        stable; adds a one-time cost when input shapes change).
#   --tf32               enables TF32 matmul/conv math on Ampere+ (big speedup, tiny
#                        precision loss). Guarded to Ampere+ at apply time.
#   --use-sage-attention routes attention through SageAttention (INT8/FP8 quantized
#                        attention) when the package is installed; falls back with a
#                        warning if the import fails.
parser.add_argument("--cudnn-benchmark", action="store_true")
parser.add_argument("--tf32", action="store_true")
parser.add_argument("--use-sage-attention", action="store_true")
# FlashAttention for cards older than the 30-series (flash-attention-legacy) is used when its
# module is installed; this leaves it out, to compare with and without.
parser.add_argument("--no-flash-legacy", action="store_true")
#   --fast-fp16-accumulation lets fp16 matmuls accumulate in fp16 instead of
#                        fp32 (torch.backends.cuda.matmul.allow_fp16_accumulation,
#                        torch >= 2.7). ComfyUI's `--fast fp16_accumulation`.
#                        ON BY DEFAULT on NVIDIA CUDA: measured on the reference
#                        RTX 2080 Ti (Turing) at +15% on Chroma (GGUF dequantizes
#                        to fp16 there) and +13-15% on SDXL, with no visible
#                        change at 1:1 up to 1304x2048 and no NaNs; it stacks
#                        with First Block Cache (Chroma 1.71x together). Off on
#                        ROCm (maps to a different BLAS, unverified), MPS and
#                        CPU. --no-fast-fp16-accumulation opts out; neither
#                        flag = the automatic choice above.
parser.add_argument("--fast-fp16-accumulation", action=argparse.BooleanOptionalAction, default=None)

# --vram-fraction  caps how much of the card THIS process may reserve, as a
#                  fraction of total VRAM. The point is NOT to save memory, it is
#                  to make over-allocation FAIL LOUDLY. On Windows the driver's
#                  sysmem fallback quietly serves an oversized allocation out of
#                  host RAM rather than returning an error, so PyTorch never
#                  raises, Forge's OOM handlers never fire, and the run looks
#                  hung while a kernel grinds over PCIe -- 100% GPU "utilisation"
#                  at ~1% memory bandwidth and well under half the power draw.
#                  A cap makes PyTorch's own allocator raise OutOfMemoryError
#                  first, and that IS caught: the VAE retries tiled and the run
#                  finishes in seconds. cuDNN workspaces (including the autotune
#                  trials --cudnn-benchmark provokes on an unseen input shape)
#                  go through the same allocator, so they are covered too.
#                  Leave headroom for the desktop compositor -- the cap counts
#                  only this process, while the fallback triggers on the card
#                  being full. 0 = off.
parser.add_argument("--vram-fraction", type=float, default=0.0)

parser.add_argument("--disable-gpu-warning", action="store_true")

args = parser.parse_known_args()[0]

# Some dynamic args that may be changed by webui rather than cmd flags.
dynamic_args = dict(
    embedding_dir='./embeddings',
    emphasis_name='original'
)
