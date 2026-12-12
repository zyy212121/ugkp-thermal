
ugkp_cuda_stack_soft=$(ulimit -S -s)
ugkp_cuda_stack_hard=$(ulimit -H -s)
if [[ "$ugkp_cuda_stack_soft" != unlimited && "$ugkp_cuda_stack_soft" -lt 262144 ]]; then
    ugkp_cuda_stack_target=262144
    if [[ "$ugkp_cuda_stack_hard" != unlimited && "$ugkp_cuda_stack_hard" -lt 262144 ]]; then
        ugkp_cuda_stack_target=$ugkp_cuda_stack_hard
    fi
    ulimit -S -s "$ugkp_cuda_stack_target"
fi
unset ugkp_cuda_stack_soft ugkp_cuda_stack_hard ugkp_cuda_stack_target







ugkp_cuda_stack_soft=$(ulimit -S -s)
ugkp_cuda_stack_hard=$(ulimit -H -s)
if [[ "$ugkp_cuda_stack_soft" != unlimited && "$ugkp_cuda_stack_soft" -lt 65536 ]]; then
    ugkp_cuda_stack_target=65536
    if [[ "$ugkp_cuda_stack_hard" != unlimited && "$ugkp_cuda_stack_hard" -lt 65536 ]]; then
        ugkp_cuda_stack_target=$ugkp_cuda_stack_hard
    fi
    ulimit -S -s "$ugkp_cuda_stack_target"
fi
unset ugkp_cuda_stack_soft ugkp_cuda_stack_hard ugkp_cuda_stack_target
ugkp_cuda_flags=()
case "${UGKWP_CUDA_FAST_COMPILE:-min}" in
    0|min|mid|max)
        ugkp_cuda_flags+=(--Ofast-compile="${UGKWP_CUDA_FAST_COMPILE:-min}")
        echo "[cuda-build] fast-compile=${UGKWP_CUDA_FAST_COMPILE:-min}; optimization level and FP flags preserved"
        ;;
    ptxas-min)
        ugkp_cuda_flags+=(-Xptxas=--Ofast-compile=min)
        echo "[cuda-build] fast-compile=ptxas-min; optimization level and FP flags preserved"
        ;;
    *) echo 'ERROR: UGKWP_CUDA_FAST_COMPILE must be 0, min, mid, max or ptxas-min' >&2; exit 2 ;;
esac





# One command log per native build, including per-translation-unit overrides.
ugkp_begin_build_record() {
    UGKP_BUILD_COMMAND_LOG=$(mktemp "${TMPDIR:-/tmp}/ugkp-commands.XXXXXXXX")
    export UGKP_BUILD_COMMAND_LOG
    trap 'rm -f -- "$UGKP_BUILD_COMMAND_LOG"' EXIT
    python3 "$1/tool/precision/build_record.py" --begin >"$UGKP_BUILD_COMMAND_LOG"
}

ugkp_log_command() {
    if [[ -n "${UGKP_BUILD_COMMAND_LOG:-}" ]]; then
        python3 -c 'import json, sys; print(json.dumps(sys.argv[1:]))' "$@" >>"$UGKP_BUILD_COMMAND_LOG"
    fi
}

ugkp_nvcc() {
    ugkp_log_command "$@"
    ugkp_run_compiler "$@"
}

ugkp_cuda_jobs="${UGKP_CUDA_JOBS:-4}"
[[ "$ugkp_cuda_jobs" =~ ^[1-9][0-9]*$ ]] || { echo 'ERROR: UGKP_CUDA_JOBS must be a positive integer' >&2; exit 2; }
ugkp_unit_outputs=()

ugkp_unit_current() {
    local output="$1" dep
    [[ -f "$output" && -f "$output.d" && -f "$output.cmd" ]] || return 1
    cmp -s "$output.cmd.new" "$output.cmd" || return 1
    for dep in $(sed -e 's/\\$//' -e 's/^[^:]*://' "$output.d"); do
        [[ -e "$dep" && ! "$dep" -nt "$output" ]] || return 1
    done
}

ugkp_nvcc_unit() {
    local compiler="$1"; shift
    local output="" previous="" arg
    for arg in "$@"; do
        [[ "$previous" == -o ]] && output="$arg"
        previous="$arg"
    done
    [[ -n "$output" ]] || { echo 'ERROR: ugkp_nvcc_unit requires -o' >&2; return 2; }
    ugkp_log_command "$compiler" "$@"
    printf '%q ' "$compiler" "$@" "${UGKP_CUDA_CACHE:-}" >"$output.cmd.new"
    rm -f "$output.failed"
    ugkp_unit_outputs+=("$output")
    if ugkp_unit_current "$output"; then
        rm -f "$output.cmd.new"
        echo "[cuda-build] up to date: ${output##*/}"
        return 0
    fi
    while (( $(jobs -rp | wc -l) >= ugkp_cuda_jobs )); do sleep 0.2; done
    (
        rm -f "$output" "$output.d" "$output.cmd"
        if ugkp_run_compiler "$compiler" "$@" -MD -MF "$output.d"; then
            mv "$output.cmd.new" "$output.cmd"
        else
            rm -f "$output" "$output.d" "$output.cmd.new"
            touch "$output.failed"
        fi
    ) &
}

ugkp_nvcc_wait() {
    wait
    local output failed=0
    for output in "${ugkp_unit_outputs[@]}"; do
        if [[ -e "$output.failed" ]]; then
            echo "[cuda-build] FAILED: ${output##*/}" >&2
            rm -f "$output.failed"
            failed=1
        fi
    done
    ugkp_unit_outputs=()
    return "$failed"
}

ugkp_host_prune_stale() {
    local object_dir="$1" object depfile dep
    [[ -d "$object_dir" ]] || return 0
    while IFS= read -r -d '' object; do
        depfile="${object%.o}.d"
        if [[ ! -f "$depfile" ]]; then
            rm -f "$object"
            continue
        fi
        for dep in $(sed -e 's/\\$//' -e 's/^[^:]*://' "$depfile"); do
            if [[ ! -e "$dep" || "$dep" -nt "$object" ]]; then
                rm -f "$object"
                break
            fi
        done
    done < <(find "$object_dir" -path "$object_dir/gpu" -prune -o -name '*.o' -print0)
}

ugkp_host_flags_changed() {
    local stamp="$1" flags="$2"
    if [[ -f "$stamp" && "$(<"$stamp")" == "$flags" ]]; then
        return 1
    fi
    mkdir -p "$(dirname "$stamp")"
    printf '%s' "$flags" >"$stamp"
}

ugkp_run_compiler() {
    local compiler="$1"; shift
    local cache="${UGKP_CUDA_CACHE:-}"
    if [[ -z "$cache" ]] && command -v ccache >/dev/null 2>&1; then cache=ccache; fi
    if [[ "$cache" == 0 || -z "$cache" ]]; then
        "$compiler" "$@"
    else
        command -v "$cache" >/dev/null || { echo "ERROR: CUDA cache command not found: $cache" >&2; return 2; }
        CCACHE_COMPILERCHECK=content CCACHE_SLOPPINESS= CCACHE_NODIRECT=true \
            "$cache" "$compiler" "$@"
    fi
}
