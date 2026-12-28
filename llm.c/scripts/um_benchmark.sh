#!/usr/bin/env bash
# Unified Memory experiments for train_gpt2_fp32.cu. Run on a GPU machine from llm.c/.
#
#   ./scripts/um_benchmark.sh test      numerical validation, all memory modes
#   ./scripts/um_benchmark.sh bench     step latency (no profiler)
#   ./scripts/um_benchmark.sh profile   page faults and migrated bytes with nsys
#
# Settings (environment variables):
#   MODES     default "explicit um um_advise um_prefetch"
#   BATCHES   default "4"
#   REPEATS   default 3 (bench only)
#   WARMUP    unmeasured runs before the benchmark, default 5 (bench only)
#   TIMEOUT   seconds per run, default 1800
#   OUT       output directory, default um_results
set -uo pipefail

ACTION="${1:-}"
MODES="${MODES:-explicit um um_advise um_prefetch}"
BATCHES="${BATCHES:-4}"
REPEATS="${REPEATS:-3}"
WARMUP="${WARMUP:-5}"
TIMEOUT="${TIMEOUT:-1800}"
OUT="${OUT:-um_results}"
# T=1024. Validation and sampling are cut to the minimum: they are not part of the timed step.
TRAIN_ARGS="-t 1024 -v 100000 -s 100000 -m 1 -g 2"
mkdir -p "$OUT"

record_environment() {
    { date -u; nvidia-smi; nvcc --version; git rev-parse HEAD; git status --short; free -m; } \
        > "$OUT/environment_$ACTION.txt" 2>&1
}

status_name() { # exit code, log file
    if [ "$1" -eq 0 ]; then echo ok
    elif [ "$1" -eq 124 ]; then echo timeout
    elif grep -q "out of memory" "$2"; then echo out_of_memory
    else echo "failed_$1"; fi
}

run_test() {
    local failed=0 mode log
    for mode in $MODES; do
        log="$OUT/test_${mode}.txt"
        MEM_MODE=$mode ./test_gpt2fp32cu > "$log" 2>&1 || true
        # "overall okay" does not include the gradient check, so look at that line too
        if grep -q "overall okay: 1" "$log" && grep -q "^TENSOR OK" "$log"; then
            echo "$mode: PASS"
        else
            echo "$mode: FAIL (see $log)"; failed=1
        fi
    done
    return $failed
}

run_bench() {
    local csv="$OUT/bench.csv" repeat batch mode log code first rest
    [ -f "$csv" ] || echo "batch,mode,repeat,status,steps,first_step_ms,mean_ms_without_first,tokens_per_s" > "$csv"
    # A cold T4 runs faster until it reaches its 70 W power cap, which favours whatever runs first.
    for repeat in $(seq 1 "$WARMUP"); do
        echo "warm-up $repeat/$WARMUP"
        MEM_MODE=explicit timeout "$TIMEOUT" ./train_gpt2fp32cu -b 4 $TRAIN_ARGS > /dev/null 2>&1
    done
    # modes are interleaved inside each repeat, so slow drift of the GPU clock hits all of them
    for batch in $BATCHES; do
        for repeat in $(seq 1 "$REPEATS"); do
            for mode in $MODES; do
                log="$OUT/bench_b${batch}_${mode}_r${repeat}.txt"
                MEM_MODE=$mode timeout "$TIMEOUT" stdbuf -oL ./train_gpt2fp32cu -b "$batch" $TRAIN_ARGS > "$log" 2>&1
                code=$?
                # The first step also allocates and populates memory, so it is reported separately.
                awk -v b="$batch" -v m="$mode" -v r="$repeat" -v st="$(status_name $code "$log")" '
                    /^step +[0-9]+\/[0-9]+:/ {
                        split($0, a, "("); split(a[2], ms, " ")
                        n++
                        if (n == 1) first = ms[1]; else sum += ms[1]
                    }
                    END {
                        if (n > 1) { mean = sum / (n - 1); printf "%s,%s,%s,%s,%d,%.2f,%.2f,%.0f\n", b, m, r, st, n, first, mean, b * 1024 * 1000 / mean }
                        else printf "%s,%s,%s,%s,%d,%s,,\n", b, m, r, st, n, first
                    }' "$log" | tee -a "$csv"
            done
        done
    done
}

run_profile() {
    local batch mode name
    if ! command -v nsys > /dev/null; then echo "nsys not found in PATH"; return 1; fi
    for batch in $BATCHES; do
        for mode in $MODES; do
            name="$OUT/profile_b${batch}_${mode}"
            # Page-fault tracing is slow: never use the step times of these runs.
            if ! MEM_MODE=$mode timeout "$TIMEOUT" nsys profile --force-overwrite=true --trace=cuda \
                --cuda-um-cpu-page-faults=true --cuda-um-gpu-page-faults=true \
                -o "$name" ./train_gpt2fp32cu -b "$batch" $TRAIN_ARGS > "${name}_run.txt" 2>&1; then
                echo "b=$batch $mode: run failed or timed out, see ${name}_run.txt"
                continue
            fi
            nsys stats --report um_total_sum --report um_sum --report cuda_gpu_mem_time_sum \
                --report cuda_gpu_mem_size_sum --report cuda_gpu_kern_sum \
                "$name.nsys-rep" > "${name}_stats.txt" 2>&1
            echo "b=$batch $mode: ${name}_stats.txt"
        done
    done
}

case "$ACTION" in
    test)    record_environment; run_test ;;
    bench)   record_environment; run_bench ;;
    profile) record_environment; run_profile ;;
    *)       sed -n '2,15p' "$0"; exit 1 ;;
esac
