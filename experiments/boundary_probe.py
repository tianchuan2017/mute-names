"""What happens if batched mute boundaries travel as lower-precision seconds?

Optional PyTorch experiment, independent of the WAV editor. It simulates a
data layout choice, not the behavior of a particular transcription model.
No recordings or model weights needed. Run with python boundary_probe.py or
python boundary_probe.py cuda. Prints tab-separated results.

Move the same 50 synthetic word intervals along a file. Each word lasts
320 ms, starts on a 20 ms grid, and has 150 ms of padding on each side.
All intervals are half-open [start, stop). Both sample rates put one
millisecond exactly on a sample. 'Core' means the unpadded 320 ms.
"""

import sys

import torch


def uncovered(left, right, ref_left, ref_right):
    """Frames of the reference interval outside the proposed interval."""
    length = torch.minimum(ref_right, right) - torch.maximum(ref_left, left)
    return ref_right - ref_left - length.clamp(min=0)


def main(device):
    torch.set_num_threads(1)
    offsets = [0, 30, 120, 300, 600]
    base = torch.tensor(offsets, device=device)[:, None] * 1000
    start = base + 200 + 20 * torch.arange(50, device=device)
    stop = start + 320
    bounds = torch.stack((start - 150, stop + 150), dim=-1)

    print("Hz", "representation", "offset_s", "cuts", "different",
          "under_masked", "core_exposed", "max_core_frames",
          "max_extra_frames", sep="\t")
    for rate in (16000, 48000):
        exact = bounds * (rate // 1000)
        a, b = exact.unbind(-1)
        c, d = start * (rate // 1000), stop * (rate // 1000)
        for dtype in (torch.float32, torch.float16, torch.bfloat16, torch.int64):
            if dtype == torch.int64:
                edges = (bounds * rate) // 1000
                assert torch.equal(edges, exact)
            else:
                # Only store seconds at the candidate precision. Always
                # convert back in float32 and round the cut outwards.
                scaled = (bounds.double() / 1000).to(dtype).float() * rate
                edges = torch.stack((scaled[..., 0].floor(),
                                     scaled[..., 1].ceil()), dim=-1).long()
            x, y = edges.unbind(-1)
            missing = uncovered(x, y, a, b)
            core = uncovered(x, y, c, d)
            extra = uncovered(a, b, x, y)
            changed = (edges != exact).any(dim=-1)
            stats = torch.stack((changed.sum(1), (missing > 0).sum(1),
                                 (core > 0).sum(1), core.amax(1),
                                 extra.amax(1)), dim=1)
            for offset, counts in zip(offsets, stats.tolist()):
                print(rate, str(dtype).split(".")[-1], offset, start.size(1),
                      *counts, sep="\t")

            # Cross-check core counts by cutting a short strip of ones.
            for left, right, first, last, gap in torch.stack(
                    (x, y, c, d, core), dim=-1).reshape(-1, 5).tolist():
                strip = bytearray([1]) * (last - first)
                i = min(len(strip), max(0, left - first))
                j = min(len(strip), max(0, right - first))
                strip[i:j] = bytes(j - i)
                assert strip.count(1) == gap


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "cpu")
