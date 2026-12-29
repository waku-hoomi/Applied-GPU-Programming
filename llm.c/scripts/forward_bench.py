"""Reproduce the T4 forward study. Run from llm.c with the starter pack."""
import argparse
import csv
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess as sp

ROOT = Path(__file__).resolve().parents[1]
FLAGS = "nvcc --use_fast_math -std=c++17 -O3 -arch=sm_75 -lineinfo".split()
TRAIN = "-b 4 -t 1024 -v 100000 -s 100000 -m 1 -g 2".split()
REFS = {"orig": "45be83f", "um": "fbba1a7", "lt": "7195c4e"}
MODES = ("base", "ln", "sm", "both")


def build(out, integration):
    sources = {"current": ROOT}
    if integration:
        sources["individual"] = "1768966"
    for label, rev in {**REFS, **sources}.items():
        if not integration and label in ("um", "lt"):
            continue
        target = out / label
        target.mkdir(exist_ok=True)
        src = ROOT
        if rev != ROOT:
            src = target / "src"
            src.mkdir(exist_ok=True)
            data = sp.check_output(["git", "-C", "..", "archive", rev, "llm.c"])
            sp.run(["tar", "-x", "--strip-components=1", "-C", src], input=data, check=True)
        for kind in ("test", "train"):
            sp.run(FLAGS + [src / f"{kind}_gpt2_fp32.cu", "-lcublas", "-lcublasLt",
                            "-o", target / kind], check=True)
    sp.run(FLAGS + ["-Xptxas=-v", "dev/cuda/profile_fp32_forward.cu", "-lcublas",
                    "-lcublasLt", "-o", out / "profile_fp32_forward"], check=True)


def config(label, integration):
    variant = "orig" if label == "warm" else label
    binary = variant if variant in REFS else "current"
    if integration and variant in MODES:
        binary = "individual"
    env = dict(os.environ, FWD_MODE=variant if variant in MODES else "both",
               MEM_MODE="um_prefetch" if variant in ("um", "merged") else "explicit",
               LT_WORKSPACE_MB="0")
    return binary, env


def validate(log):
    text = log.read_text()
    loss = re.findall(r"^loss ok at step (\d+): ([0-9.]+) ([0-9.]+)$", text, re.M)
    required = ["OK (LOGITS)", "TENSOR OK", "overall okay: 1"]
    if (any(s not in text.splitlines() for s in required) or "LOSS OK:" not in text
            or [int(row[0]) for row in loss] != list(range(10))
            or re.search(r"\b(?:nan|inf|MISMATCH)\b", text, re.I)):
        raise ValueError(f"validation failed: {log}")
    return float(loss[-1][1]), max(abs(float(a)-float(b)) for _, a, b in loss)


def parse_steps(log):
    steps = re.findall(r"^step +(\d+)/74: train loss ([0-9.]+) \(([0-9.]+) ms,", log.read_text(), re.M)
    if [int(s[0]) for s in steps] != list(range(1, 75)):
        raise ValueError(f"incomplete or non-finite run: {log}")
    return [(int(i), float(loss), float(ms)) for i, loss, ms in steps]


def summarize(out, labels):
    with (out/"steps.csv").open("w", newline="") as raw, (out/"training.csv").open("w", newline="") as table:
        writer = csv.writer(raw)
        writer.writerow(["variant", "step", "loss", "ms"])
        summary = csv.writer(table)
        summary.writerow(["variant", "loss9", "max_loss_error", "first_ms", "mean_ms_2_74",
                          "median_ms_2_74", "tokens_s", "mean_ms_1_74"])
        for label in labels:
            loss9, error = validate(out/f"{label}.check")
            steps = parse_steps(out/f"{label}.train")
            writer.writerows([[label, *row] for row in steps])
            times = [s[2] for s in steps]
            avg = statistics.mean(times[1:])
            summary.writerow([label, loss9, round(error, 7), times[0], round(avg, 3),
                              round(statistics.median(times[1:]), 3), round(4096000/avg, 1),
                              round(statistics.mean(times), 3)])


def short_data(out, count):
    # Keep one extra target token. The original training file is unchanged.
    n = count * 4096 + 1
    subset = out / f"short{count}.bin"
    buf = bytearray(Path("dev/data/tinyshakespeare/tiny_shakespeare_train.bin").read_bytes()[:1024+2*n])
    struct.pack_into("<i", buf, 8, n)
    subset.write_bytes(buf)
    return subset


def order_check(out, integration):
    subset = short_data(out, 12)
    with (out/"order.csv").open("w", newline="") as f:
        rows = csv.writer(f)
        rows.writerow(["run", "variant", "step", "ms"])
        for i, label in enumerate(["base", "both", "both", "base"], 1):
            binary, env = config(label, integration)
            log = out / f"order{i}.txt"
            with log.open("w") as stream:
                sp.run([out/binary/"train", *TRAIN, "-i", subset], env=env, stdout=stream, check=True)
            steps = re.findall(r"^step +(\d+)/12: train loss [0-9.]+ \(([0-9.]+) ms,", log.read_text(), re.M)
            if len(steps) != 12:
                raise ValueError(f"incomplete order check: {log}")
            rows.writerows([[i, label, *row] for row in steps])
            f.flush()


def profile(out, label, integration):
    # Four train steps, two validation forwards and one sampling forward.
    subset = short_data(out, 4)
    binary, env = config(label, integration)
    prefix = out / label / "nsys"
    prefix.parent.mkdir(exist_ok=True)
    cmd = ["nsys", "profile", "--force-overwrite=true", "--trace=cuda",
           "--cuda-um-cpu-page-faults=true", "--cuda-um-gpu-page-faults=true",
           "-o", prefix, out/binary/"train", *TRAIN, "-i", subset]
    sp.run(cmd, check=True, env=env)
    with (out/f"{label}.stats").open("w") as f:
        sp.run(["nsys", "stats", "--report", "cuda_gpu_kern_sum,um_total_sum,um_sum",
                "--format", "csv", str(prefix)+".nsys-rep"], stdout=f, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "check", "micro", "ncu", "train", "order", "nsys", "summary"])
    parser.add_argument("--out", type=Path, default=Path("/tmp/forward-study"))
    parser.add_argument("--integration", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    labels = [*MODES, "orig"] + (["um", "lt", "merged"] if args.integration else [])
    if args.action == "build":
        build(out, args.integration)
    elif args.action == "micro":
        with (out/"forward.csv").open("w") as f:
            sp.run([out/"profile_fp32_forward"], stdout=f, check=True)
    elif args.action == "ncu":
        metrics = ("dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,"
                   "sm__throughput.avg.pct_of_peak_sustained_elapsed,smsp__inst_executed.sum,"
                   "sm__warps_active.avg.pct_of_peak_sustained_active")
        for key, skip in [("layernorm", 4), ("softmax", 6)]:
            # Skip the small correctness cases, then collect one baseline/cached pair.
            sp.run(["ncu", "--kernel-name", "regex:"+key, "--launch-skip", str(skip),
                    "--launch-count", "2", "--csv", "--print-units", "base", "--log-file",
                    out/f"{key}.ncu.csv", "--metrics", metrics, out/"profile_fp32_forward"], check=True)
    elif args.action == "summary":
        summarize(out, labels)
    elif args.action == "order":
        order_check(out, args.integration)
    elif args.action == "nsys":
        for label in labels:
            if label not in ("ln", "sm", "orig"):
                profile(out, label, args.integration)
    else:
        test = args.action == "check"
        for label in labels if test else ["warm", *labels]:
            print(args.action, label, flush=True)
            binary, env = config(label, args.integration)
            log = out / (label + (".check" if test else ".train"))
            cmd = [out/binary/"test"] if test else [out/binary/"train", *TRAIN]
            if not test and label != "warm":
                validate(out/f"{label}.check")
            with log.open("w") as f:
                sp.run(cmd, stdout=f, stderr=sp.STDOUT, env=env, check=True)
            if test:
                print(validate(log))
            else:
                parse_steps(log)


if __name__ == "__main__":
    main()
