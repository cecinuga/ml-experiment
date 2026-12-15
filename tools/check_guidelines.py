"""Check, on this machine, every rule of AGENTS.md that states a fact about PyTorch or NumPy.

AGENTS.md says, for example, that inference_mode lowers peak memory or that a float16 sum of
squares overflows. A rule like that is only valid while it is true for the library versions and
the CPU in use, so each one has a check here with the same ID as in AGENTS.md. A check measures
both sides of its claim and passes only if the measurement agrees with the claim. Run it again
after upgrading PyTorch or NumPy, or on a new machine; a rule whose check fails is fixed or removed.

How it measures:

* Memory: each side runs in a fresh Python process, and the check reads the peak resident memory
  (RSS) that side added. On Linux the peak counter is reset just before the measured code
  (/proc/self/clear_refs), so the number is exact; elsewhere it is the rise of the process's
  high-water mark, a lower bound. tracemalloc would not do: it does not see PyTorch's allocator
  (rule B2 checks exactly that).
* Time: warm-up calls are discarded (rule B1 shows why) and the median of several calls is kept.

Needs only torch and numpy. Runs in under a minute on a 4-core CPU and needs about 1.5 GB of free
RAM: the checks run one process at a time, and the largest (M2) peaks there.
"""

from __future__ import annotations

import argparse
import io
import json
import statistics
import subprocess
import sys
import textwrap
import time
import tracemalloc
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

# ----------------------------------------------------------------------------------------------
# Measuring helpers
# ----------------------------------------------------------------------------------------------

# Prepended to every child process. Defines peak_mb(): the peak RSS, in MB, reached since
# reset_peak() was called (Linux), or since the process started (other systems).
_CHILD_PRELUDE = '''
import json, resource, sys, time
import numpy as np
import torch

torch.manual_seed(0)
np.random.seed(0)

def _status_mb(key):
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(key + ":"):
                return int(line.split()[1]) / 1024          # the file reports kB
    raise KeyError(key)

def reset_peak():
    """Linux: set the peak-RSS counter back to the current RSS. Returns the RSS it starts from."""
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
        return _status_mb("VmRSS")
    except OSError:
        return None

def peak_mb():
    try:
        return _status_mb("VmHWM")
    except (OSError, KeyError):
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return r / 2**20 if sys.platform == "darwin" else r / 2**10   # bytes on macOS, KiB on Linux

result = {}
'''

# Wraps the measured snippet. base_mb is the memory the snippet starts from; snippets may read it.
_CHILD_MEASURE = '''
_start = reset_peak()
base_mb = _start if _start is not None else peak_mb()
_t0 = time.perf_counter()
{body}
result["seconds"] = time.perf_counter() - _t0
result["peak_mb"] = peak_mb() - base_mb
print(json.dumps(result))
'''


def run_child(setup: str, body: str) -> dict:
    """Run `setup`, then `body`, in a fresh Python process.

    Returns the dict `result` that the snippets may fill, plus `peak_mb` (the peak RSS that `body`
    added above the memory in use when it started) and `seconds` (the wall time of `body`).
    """
    code = _CHILD_PRELUDE + textwrap.dedent(setup) + _CHILD_MEASURE.format(body=textwrap.dedent(body))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise RuntimeError(f"child process failed:\n{out.stderr}")
    return json.loads(out.stdout.strip().splitlines()[-1])


def median_seconds(fn: Callable[[], object], repeats: int = 7, warmup: int = 2) -> float:
    """Median wall time of `fn()` over `repeats` calls, after `warmup` calls that are not timed."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


# A conv stack shared by several memory checks: 8 conv + GELU pairs at 32 channels. With a
# (8, 32, 128, 128) float32 input every activation is 16 MB, so autograd keeps ~256 MB of them.
_CONV_STACK = """
net = torch.nn.Sequential(*[torch.nn.Sequential(torch.nn.Conv2d(32, 32, 3, padding=1), torch.nn.GELU())
                            for _ in range(8)])
"""


# ----------------------------------------------------------------------------------------------
# The checks. Each returns what it measured, as text, and whether that supports the claim.
# ----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Check:
    rule: str                         # the ID used in AGENTS.md
    claim: str                        # the rule's claim, one line
    run: Callable[[], tuple[str, bool]]


CHECKS: list[Check] = []


def check(rule: str, claim: str):
    """Register the decorated function as the check of `rule`."""
    def register(fn: Callable[[], tuple[str, bool]]):
        CHECKS.append(Check(rule, claim, fn))
        return fn
    return register


@check("M1", "inference_mode (or no_grad) stops autograd from keeping activations")
def _m1():
    setup = _CONV_STACK + "x = torch.randn(8, 32, 128, 128)\n"
    grad = run_child(setup, "y = net(x)")["peak_mb"]
    infer = run_child(setup, "with torch.inference_mode():\n    y = net(x)")["peak_mb"]
    measured = f"forward peak +{grad:.0f} MB with autograd, +{infer:.0f} MB in inference_mode"
    return measured, infer < 0.5 * grad


@check("M2", "a loss kept as a tensor keeps its graph alive; keep loss.item() instead")
def _m2():
    setup = _CONV_STACK + "x = torch.randn(2, 32, 128, 128)\n"
    loop = "total = 0\nfor _ in range(10):\n    total = total + net(x).square().mean(){}\n"
    as_tensor = run_child(setup, loop.format(""))["peak_mb"]
    as_float = run_child(setup, loop.format(".item()"))["peak_mb"]
    measured = f"10-batch validation loop: +{as_tensor:.0f} MB summing tensors, +{as_float:.0f} MB summing .item()"
    return measured, as_float < 0.3 * as_tensor


@check("M3", "writing into a preallocated output peaks at 1x its size; stacking a list at 2x")
def _m3():
    setup = "T, shape = 128, (3, 256, 256)      # 100 MB of float32 frames\n"
    stacked = run_child(setup, "out = torch.stack([torch.rand(shape) for _ in range(T)])")["peak_mb"]
    prealloc = run_child(setup, "out = torch.empty(T, *shape)\nfor t in range(T):\n    out[t] = torch.rand(shape)")
    prealloc = prealloc["peak_mb"]
    measured = f"100 MB of frames: +{stacked:.0f} MB via list + stack, +{prealloc:.0f} MB preallocated"
    return measured, prealloc < 0.7 * stacked


@check("M4", "processing a long clip in chunks bounds peak memory by the chunk, same result")
def _m4():
    setup = """
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 32, 3, padding=1), torch.nn.GELU(),
                              torch.nn.Conv2d(32, 3, 3, padding=1))
    clip = torch.rand(32, 3, 256, 256)                       # 25 MB in, 268 MB of activations at once
    """
    whole = run_child(setup, "with torch.inference_mode():\n    out = net(clip)")["peak_mb"]
    chunked = run_child(setup, """
    with torch.inference_mode():
        out = torch.empty_like(clip)
        for t in range(0, len(clip), 2):
            out[t:t + 2] = net(clip[t:t + 2])
    """)["peak_mb"]
    # Same numbers? Checked in this process on a smaller clip.
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 16, 3, padding=1), torch.nn.GELU(),
                              torch.nn.Conv2d(16, 3, 3, padding=1))
    clip = torch.rand(8, 3, 64, 64)
    with torch.inference_mode():
        diff = (net(clip) - torch.cat([net(clip[t:t + 2]) for t in range(0, 8, 2)])).abs().max().item()
    measured = f"32 frames 256 px: +{whole:.0f} MB at once, +{chunked:.0f} MB in chunks of 2; max |diff| {diff:.1e}"
    return measured, chunked < 0.3 * whole and diff < 1e-5


@check("M5", "a slice is a view that keeps the whole buffer alive; torch.save of a view writes it all")
def _m5():
    big = torch.zeros(2**24)                                    # 64 MB
    saved_view, saved_clone = io.BytesIO(), io.BytesIO()
    torch.save(big[:1000], saved_view)
    torch.save(big[:1000].clone(), saved_clone)
    arr = np.zeros(2**24, np.float32)
    kept = arr[:1000].base.nbytes                               # what a 4 kB slice keeps alive
    view_mb, clone_kb, kept_mb = saved_view.tell() / 2**20, saved_clone.tell() / 2**10, kept / 2**20
    measured = (f"1000 floats of a 64 MB tensor: saved view {view_mb:.0f} MB, saved clone {clone_kb:.0f} kB; "
                f"NumPy slice keeps {kept_mb:.0f} MB alive")
    return measured, view_mb > 60 and clone_kb < 100 and kept_mb > 60


@check("M6", "activation checkpointing cuts saved activations and costs compute; peak RSS may not follow")
def _m6():
    # Six training steps: the peak RSS of a loop is only reached after a few steps (rule B3), and the
    # first steps are slow (rule B1), so the time kept is the median of steps 3 to 6. A hook counts the
    # bytes autograd saves during one forward pass.
    setup = """
    net = torch.nn.Sequential(*[torch.nn.Sequential(torch.nn.Conv2d(32, 32, 3, padding=1), torch.nn.GELU())
                                for _ in range(16)])
    x = torch.randn(4, 32, 96, 96)
    saved = [0]

    def pack(t):
        saved[0] += t.numel() * t.element_size()
        return t

    def step(ckpt):
        saved[0] = 0
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            y = torch.utils.checkpoint.checkpoint_sequential(net, 4, x, use_reentrant=False) if ckpt else net(x)
        y.square().mean().backward()
    """
    body = """
    import statistics
    times = []
    for _ in range(6):
        t0 = time.perf_counter()
        step({ckpt})
        times.append(time.perf_counter() - t0)
    result["step_s"], result["saved_mb"] = statistics.median(times[2:]), saved[0] / 2**20
    """
    plain = run_child(setup, body.format(ckpt=False))
    ckpt = run_child(setup, body.format(ckpt=True))
    # Same gradients? Checked in this process on a smaller net.
    torch.manual_seed(0)
    net = torch.nn.Sequential(*[torch.nn.Sequential(torch.nn.Conv2d(8, 8, 3, padding=1), torch.nn.GELU())
                                for _ in range(4)])
    x = torch.randn(2, 8, 32, 32)
    net(x).square().mean().backward()
    g0 = [p.grad.clone() for p in net.parameters()]
    net.zero_grad()
    torch.utils.checkpoint.checkpoint_sequential(net, 2, x, use_reentrant=False).square().mean().backward()
    same = all(torch.allclose(a, p.grad, rtol=1e-5, atol=1e-7) for a, p in zip(g0, net.parameters()))
    measured = (f"16 conv layers, 4 segments: saved {plain['saved_mb']:.0f} -> {ckpt['saved_mb']:.0f} MB, "
                f"peak RSS +{plain['peak_mb']:.0f} -> +{ckpt['peak_mb']:.0f} MB, "
                f"step time x{ckpt['step_s'] / plain['step_s']:.2f}, same gradients: {same}")
    return measured, ckpt["saved_mb"] < 0.5 * plain["saved_mb"] and ckpt["step_s"] > plain["step_s"] and same


@check("M7", "in-place ops save memory at inference; autograd refuses them on tensors it saved")
def _m7():
    setup = "x = torch.rand(2**25)                # 128 MB\n"
    copies = run_child(setup, "y = x * 2\ny = y + 1\ny = y.clamp(0, 2)")["peak_mb"]
    inplace = run_child(setup, "x.mul_(2).add_(1).clamp_(0, 2)")["peak_mb"]
    a = torch.randn(10, requires_grad=True)
    b = a.sigmoid()                                             # sigmoid saves its output for backward
    b.mul_(2)
    try:
        b.sum().backward()
        refused = False
    except RuntimeError:
        refused = True
    measured = (f"3 ops on 128 MB: +{copies:.0f} MB out of place, +{inplace:.0f} MB in place; "
                f"in-place on a saved tensor raises: {refused}")
    return measured, inplace < 0.25 * copies and refused


@check("T1", "a vectorised array op is orders of magnitude faster than a Python loop over elements")
def _t1():
    img = np.random.default_rng(0).random((120, 160, 3), dtype=np.float32)
    w = np.array([0.299, 0.587, 0.114], np.float32)

    def loop():
        out = np.empty(img.shape[:2], np.float32)
        for i in range(img.shape[0]):
            for j in range(img.shape[1]):
                out[i, j] = img[i, j, 0] * w[0] + img[i, j, 1] * w[1] + img[i, j, 2] * w[2]
        return out

    t_loop = median_seconds(loop, repeats=3, warmup=1)
    t_vec = median_seconds(lambda: img @ w)
    measured = (f"luma of a 160x120 image: loop {t_loop * 1e3:.0f} ms, vectorised {t_vec * 1e3:.3f} ms "
                f"(x{t_loop / t_vec:.0f})")
    return measured, t_loop > 20 * t_vec


@check("T2", "channels_last speeds up a ConvNeXt-style conv block on CPU (measure your own)")
def _t2():
    torch.manual_seed(0)
    block = torch.nn.Sequential(torch.nn.Conv2d(64, 64, 7, padding=3, groups=64), torch.nn.Conv2d(64, 256, 1),
                                torch.nn.GELU(), torch.nn.Conv2d(256, 64, 1)).eval()
    x = torch.randn(2, 64, 120, 160)
    with torch.inference_mode():
        t_nchw = median_seconds(lambda: block(x))
        block_cl, x_cl = block.to(memory_format=torch.channels_last), x.to(memory_format=torch.channels_last)
        t_nhwc = median_seconds(lambda: block_cl(x_cl))
    measured = f"dw7x7 + MLP block, 2x64x120x160: {t_nchw * 1e3:.1f} ms NCHW, {t_nhwc * 1e3:.1f} ms channels_last"
    return measured, t_nhwc < 0.9 * t_nchw


@check("T3", "the same maths can differ in speed by layout: x.norm vs sum-of-squares on channels_last")
def _t3():
    torch.manual_seed(0)
    x = torch.randn(2, 192, 60, 80).to(memory_format=torch.channels_last)
    def by_norm():
        return x.norm(p=2, dim=(2, 3), keepdim=True)

    def by_sum():
        return (x * x).sum(dim=(2, 3), keepdim=True).sqrt()

    with torch.inference_mode():
        t_norm, t_sum = median_seconds(by_norm), median_seconds(by_sum)
        diff = (by_norm() - by_sum()).abs().max().item()
    measured = (f"L2 over H,W of a channels_last 2x192x60x80 map: norm {t_norm * 1e3:.2f} ms, "
                f"sum-sqrt {t_sum * 1e3:.2f} ms (x{t_norm / t_sum:.1f}); max |diff| {diff:.1e}")
    return measured, t_sum < 0.8 * t_norm and diff < 1e-3


@check("N1", "float16 overflows past 65504: accumulate reductions in float32")
def _n1():
    x = (torch.randn(25_000, generator=torch.Generator().manual_seed(0)) * 2).half()   # RMS 2
    half = (x * x).sum().item()
    full = (x.float() * x.float()).sum().item()
    measured = f"sum of 25k squares (RMS 2): float16 {half}, float32 {full:.0f}"
    return measured, half == float("inf") and np.isfinite(full)


@check("N2", "NumPy defaults to float64: pin float32 at the boundary or pay 2x memory and dtype errors")
def _n2():
    t = torch.from_numpy(np.random.default_rng(0).random((1, 3, 8, 8)))
    conv = torch.nn.Conv2d(3, 4, 3)
    try:
        conv(t)
        raised = False
    except RuntimeError:
        raised = True
    measured = f"torch.from_numpy(rng.random(...)) is {t.dtype}; float32 conv on it raises: {raised}"
    return measured, t.dtype == torch.float64 and raised


@check("N3", "E[x^2] - E[x]^2 in float32 destroys the variance of offset data; centre first")
def _n3():
    x = (1e4 + np.random.default_rng(0).standard_normal(1_000_000)).astype(np.float32)
    ref = x.astype(np.float64).var()
    naive = float(np.mean(x * x) - np.mean(x) ** 2)
    centred = float(np.mean((x - x.mean()) ** 2))
    err_naive, err_centred = abs(naive - ref) / ref, abs(centred - ref) / ref
    measured = (f"variance of 1e4 + N(0,1): true {ref:.4f}, one-pass {naive:.1f} ({err_naive:.0%} off), "
                f"centred {centred:.4f} ({err_centred:.1e} off)")
    return measured, err_naive > 0.1 and err_centred < 1e-3


@check("N4", "log(sum(exp(x))) overflows for large x; torch.logsumexp does not")
def _n4():
    x = torch.tensor([1000.0, 1000.0])
    naive = torch.log(torch.exp(x).sum()).item()
    stable = torch.logsumexp(x, 0).item()
    measured = f"x = [1000, 1000]: naive {naive}, logsumexp {stable:.3f}"
    return measured, naive == float("inf") and abs(stable - (1000 + np.log(2))) < 1e-3


@check("R1", "with fixed seeds, a CPU training run is bit-identical across fresh processes")
def _r1():
    body = """
    import hashlib
    torch.manual_seed(1234)
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 16, 3, padding=1), torch.nn.GELU(),
                              torch.nn.Conv2d(16, 3, 3, padding=1))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    for _ in range(5):
        x = torch.rand(4, 3, 64, 64)
        loss = (net(x) - x).abs().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    result["sha"] = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in net.parameters())).hexdigest()
    """
    a, b = run_child("", body)["sha"], run_child("", body)["sha"]
    return f"5 AdamW steps, two processes: weights sha256 {a[:12]} vs {b[:12]}", a == b


@check("B1", "the first call can be much slower than the steady state, by an amount that depends on the code")
def _b1():
    # Three kinds of call, each timed 6 times in a fresh process: first call / median of the other 5.
    body = """
    import statistics
    import torch.utils.checkpoint
    net = torch.nn.Sequential(*[torch.nn.Sequential(torch.nn.Conv2d(32, 32, 3, padding=1), torch.nn.GELU())
                                for _ in range(8)])
    x = torch.randn(2, 32, 96, 96)

    def infer():
        with torch.inference_mode():
            net(x)

    def train():
        net(x).square().mean().backward()

    def train_ckpt():
        torch.utils.checkpoint.checkpoint_sequential(net, 4, x, use_reentrant=False).square().mean().backward()

    result["ratios"] = {}
    for name, fn in [("inference", infer), ("train step", train), ("checkpointed train step", train_ckpt)]:
        times = []
        for _ in range(6):
            t0 = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t0)
        result["ratios"][name] = times[0] / statistics.median(times[1:])
    """
    ratios = run_child("", body)["ratios"]
    measured = "first call / steady median: " + ", ".join(f"{name} x{r:.1f}" for name, r in ratios.items())
    return measured, max(ratios.values()) > 1.5


@check("B2", "tracemalloc does not see PyTorch tensors: measure peak RSS instead")
def _b2():
    tracemalloc.start()
    t = torch.ones(2**25)                                       # 128 MB, written so it is resident
    torch_mb = tracemalloc.get_traced_memory()[0] / 2**20
    del t
    tracemalloc.stop()
    tracemalloc.start()
    a = np.ones(2**25, np.float32)                              # 128 MB
    numpy_mb = tracemalloc.get_traced_memory()[0] / 2**20
    del a
    tracemalloc.stop()
    measured = f"128 MB allocated: tracemalloc sees {torch_mb:.1f} MB for torch, {numpy_mb:.0f} MB for numpy"
    return measured, torch_mb < 1 and numpy_mb > 120


@check("B3", "a training loop's peak RSS is reached after several steps, not the first")
def _b3():
    # The allocator keeps and fragments freed blocks, so resident memory keeps rising for a few steps
    # even though every step allocates the same tensors.
    body = """
    net = torch.nn.Sequential(*[torch.nn.Sequential(torch.nn.Conv2d(32, 32, 3, padding=1), torch.nn.GELU())
                                for _ in range(16)])
    x = torch.randn(4, 32, 96, 96)
    peaks = []
    for _ in range(4):
        net(x).square().mean().backward()
        peaks.append(peak_mb() - base_mb)
    result["peaks"] = peaks
    """
    peaks = run_child("", body)["peaks"]
    measured = "peak RSS after each of 4 identical train steps: " + ", ".join(f"+{v:.0f}" for v in peaks) + " MB"
    return measured, peaks[-1] > 1.1 * peaks[0]


# ----------------------------------------------------------------------------------------------
# Command line
# ----------------------------------------------------------------------------------------------

def main() -> int:
    ids = [c.rule for c in CHECKS]
    parser = argparse.ArgumentParser(
        description="Check the empirical rules of AGENTS.md on this machine.",
        epilog="examples:\n"
               "  python tools/check_guidelines.py              # every check, about a minute\n"
               "  python tools/check_guidelines.py --only M1 N3 # two checks\n"
               "  python tools/check_guidelines.py --list       # the rules and their claims",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sel = parser.add_argument_group("selection")
    sel.add_argument("--only", nargs="+", metavar="ID", choices=ids,
                     help=f"run only these rules, by ID ({', '.join(ids)}). Default: all")
    sel.add_argument("--list", action="store_true",
                     help="print the rules and their claims, run nothing. Default: off")
    args = parser.parse_args()

    chosen = [c for c in CHECKS if not args.only or c.rule in args.only]
    if args.list:
        for c in chosen:
            print(f"{c.rule:<4}{c.claim}")
        return 0

    print(f"torch {torch.__version__}, numpy {np.__version__}, {torch.get_num_threads()} threads, "
          f"Python {sys.version.split()[0]}")
    failed = []
    for c in chosen:
        measured, ok = c.run()
        print(f"{c.rule:<4}{'PASS' if ok else 'FAIL'}  {c.claim}\n          {measured}", flush=True)
        if not ok:
            failed.append(c.rule)
    summary = f"\n{len(chosen) - len(failed)}/{len(chosen)} rules hold on this machine"
    print(summary + (f"; failed: {' '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
