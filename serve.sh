#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: ./serve.sh [q6|q4|qwen38] [--ctx N] [--mtp] [--no-ngram]
                  [--devices Vulkan0,Vulkan1] [--bin PATH] [--model-path PATH]
                  [--host 127.0.0.1] [--port 8080] [--threads N] [--dry-run]
                  [-- extra llama-server args...]

Selects a Vulkan memory plan and starts llama-server. The default model is q6.
--dry-run prints the plan without starting the server; it still discovers GPUs.
ngram-v2 drafts are on by default (with --mtp next to MTP); --no-ngram turns them off.
EOF
}

die() { printf '%s\n' "$*" >&2; exit 1; }

# Match PowerShell's signed 32-bit integer parameters and decimal conversion.
integer() {
    local value=$1
    [[ $value =~ ^-?[0-9]+$ ]] || return 1
    LC_ALL=C awk -v value="$value" 'BEGIN {
        if (value < -2147483648 || value > 2147483647) exit 1
        printf "%.0f", value
    }'
}

model=q6; model_set=0; ctx=0; mtp=0; ngram=1; devices=''; bin=''; model_path=''
listen=127.0.0.1; port=8080; threads=0; dry_run=0; extra=()
while (($#)); do
    case $1 in
        -h|--help) usage; exit 0 ;;
        --ctx|--devices|--bin|--model-path|--host|--port|--threads)
            option=$1
            (($# >= 2)) || die "missing value for $option"
            case $option in
                --ctx) ctx=$(integer "$2") || die "invalid integer for $option: $2" ;;
                --devices) devices=$2 ;;
                --bin) bin=$2 ;;
                --model-path) model_path=$2 ;;
                --host) listen=$2 ;;
                --port) port=$(integer "$2") || die "invalid integer for $option: $2" ;;
                --threads) threads=$(integer "$2") || die "invalid integer for $option: $2" ;;
            esac
            shift 2 ;;
        --mtp) mtp=1; shift ;;
        --no-ngram) ngram=0; shift ;;
        --dry-run) dry_run=1; shift ;;
        --) shift; extra=("$@"); break ;;
        q6|q4|qwen38)
            ((model_set == 0)) || die 'specify only one model'
            model=$1; model_set=1; shift ;;
        *) die "unknown argument: $1 (use --help for usage)" ;;
    esac
done

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# Weight, expert/cache and recurrent-state sizes are in MiB; KV/index sizes
# are KiB per token over all layers, matching serve.ps1. Two cards (D168): lw / ex: file MiB of each layer / of its
# experts, out: output layer, mtpw: MTP block, emb: token_embd, pad: what the Vulkan buffers add.
lw=''; ex=''; out=0; mtpw=0; emb=0; pad=1
case $model in
    q6)
        name='Qwen4-35B-A3B UD-Q6_K_XL'; moe=1
        W=27792; E=636; S=159; L=40; kv=10; idx=2.66; rs=37; attn=10; kvq4=0
        lw="678 718 678 674$(printf ' 678 678 678 674%.0s' {1..9})"; ex="$(printf ' 630%.0s' {1..40})"
        out=519.5; mtpw=873; emb=515.3; pad=1.009
        default_file='models/Qwen4-35B-A3B/UD-Q6_K_XL/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf'
        hf='hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q6_K_XL/*" --local-dir models/Qwen4-35B-A3B'
        file2=''; hf2='' ;;
    q4)
        name='Qwen4-35B-A3B UD-Q4_K_M'; moe=1
        W=21674; E=459; S=112; L=40; kv=10; idx=2.66; rs=37; attn=10; kvq4=0
        lw="496 536 496 492 496 496 496 492$(printf ' 512 512 512 508%.0s' {1..6})$(printf ' 610 610 610 606%.0s' {1..2})"
        ex="$(printf ' 448%.0s' {1..8})$(printf ' 464%.0s' {1..24})$(printf ' 562%.0s' {1..8})"
        out=519.5; mtpw=566; emb=333.4; pad=1.0015
        default_file='models/Qwen4-35B-A3B/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
        hf='hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_M/*" --local-dir models/Qwen4-35B-A3B'
        file2=''; hf2='' ;;
    qwen38)
        name='Qwen3.8-27B (dense)'; moe=0
        W=0; E=0; S=0; L=0; kv=32; kvq4=18; idx=0; rs=150; attn=16
        default_file='models/Qwen3.8-27B-UD-IQ4_XS.gguf'
        file2='models/Qwen3.8-27B-UD-Q4_K_M.gguf'
        hf='hf download unsloth/Qwen3.8-27B-GGUF --include "*UD-IQ4_XS*" --local-dir models'
        hf2='hf download unsloth/Qwen3.8-27B-GGUF --include "*UD-Q4_K_M*" --local-dir models' ;;
esac

if [[ -z $bin ]]; then
    # Vulkan builds first: the plans are for Vulkan (build-rocm* sorts before build-vulkan-*)
    for candidate in build-vulkan/bin/llama-server build/bin/llama-server build*vulkan*/bin/llama-server build*/bin/llama-server; do
        if [[ -f $candidate ]]; then bin=$candidate; break; fi
    done
fi
[[ -n $bin && -f $bin ]] || die 'llama-server not found: run ./build.sh first, or pass --bin <path>'
[[ -x $bin ]] || die "llama-server is not executable: $bin"
bin="$(cd -- "$(dirname -- "$bin")" && pwd -P)/$(basename -- "$bin")"

command -v pgrep >/dev/null 2>&1 || die 'pgrep not found: install procps (procps-ng on Fedora)'
if pgrep -x llama-server >/dev/null; then
    die 'another llama-server is running; stop it first (its memory would count as taken)'
else
    status=$?
    ((status == 1)) || die "pgrep failed (exit $status); cannot check for a running server"
fi

if ! device_output=$("$bin" --list-devices 2>&1); then
    printf '%s\n' "$device_output" >&2
    die 'llama-server --list-devices failed'
fi
all_count=0; all_dev=(); all_name=(); all_total=(); all_free=()
device_pattern='^[[:space:]]*([[:alnum:]_]+[0-9]+): (.+) \(([0-9]+) MiB, ([0-9]+) MiB free\)'
while IFS= read -r line; do
    if [[ $line =~ $device_pattern ]]; then
        dev=${BASH_REMATCH[1]}; detected_name=${BASH_REMATCH[2]}
        total=${BASH_REMATCH[3]}; free=${BASH_REMATCH[4]}
        lower_name=${detected_name,,}
        if [[ $lower_name =~ graphics[[:space:]]*$ && ! $lower_name =~ (^|[^[:alnum:]_])rx([^[:alnum:]_]|$) ]]; then
            continue
        fi
        all_dev[all_count]=$dev; all_name[all_count]=$detected_name
        all_total[all_count]=$total; all_free[all_count]=$free
        all_count=$((all_count + 1))
    fi
done <<< "$device_output"

# Explicit lists retain their order; otherwise choose the two devices with the
# most free memory, preserving discovery order for ties.
order=(); gpu_count=0
if [[ -n $devices ]]; then
    IFS=',' read -r -a wanted <<< "$devices"
    for dev in "${wanted[@]}"; do
        for ((i=0; i<all_count; i++)); do
            if [[ ${all_dev[i],,} == "${dev,,}" ]]; then
                order[gpu_count]=$i; gpu_count=$((gpu_count + 1))
            fi
        done
    done
else
    for ((i=0; i<all_count; i++)); do
        pos=$gpu_count
        for ((j=0; j<gpu_count; j++)); do
            if ((10#${all_free[i]} > 10#${all_free[order[j]]})); then pos=$j; break; fi
        done
        if ((pos < 2)); then
            if ((gpu_count > 0 && pos == 0)); then order[1]=${order[0]}; fi
            order[pos]=$i
            if ((gpu_count < 2)); then gpu_count=$((gpu_count + 1)); fi
        fi
    done
fi
((gpu_count > 0)) || die 'no discrete GPU found (llama-server --list-devices)'
gpu_dev=(); gpu_name=(); gpu_total=(); gpu_free=()
for ((i=0; i<gpu_count; i++)); do
    j=${order[i]}
    gpu_dev[i]=${all_dev[j]}; gpu_name[i]=${all_name[j]}
    gpu_total[i]=${all_total[j]}; gpu_free[i]=${all_free[j]}
done

ram_mib=$(LC_ALL=C awk '/^MemTotal:/ { printf "%.0f", $2 / 1024; found=1; exit } END { if (!found) exit 1 }' /proc/meminfo) || die 'cannot read MemTotal from /proc/meminfo'
if ((threads <= 0)); then
    threads=0
    if command -v lscpu >/dev/null 2>&1; then
        if core_count=$(lscpu -p=Core,Socket 2>/dev/null | awk '!/^#/ && NF' | sort -u | wc -l); then
            threads=$(integer "${core_count//[[:space:]]/}") || threads=0
        fi
    fi
    if ((threads <= 0)); then threads=$(nproc) || die 'cannot determine CPU count'; fi
fi

file=${model_path:-$default_file}
if [[ $model == qwen38 && -z $model_path && $gpu_count -ge 2 && -f $file2 ]]; then file=$file2; fi
if [[ ! -f $file ]]; then
    printf 'model not found: %s\ndownload it with:\n  pip install -U huggingface_hub\n' "$file"
    if [[ $model == qwen38 && $gpu_count -ge 2 ]]; then printf '  %s\n' "$hf2"; else printf '  %s\n' "$hf"; fi
    exit 1
fi

if ((ctx <= 0)); then
    if ((moe || gpu_count >= 2)); then ctx=98304; else ctx=49152; fi
fi
file_bytes=0
if (( ! moe )); then file_bytes=$(wc -c < "$file"); fi

# Calculate fractional budgets in awk. round_even matches .NET's default
# midpoint-to-even rounding, including PowerShell's casts to [int].
plan=$(printf '%s\n' "${gpu_free[@]}" | LC_ALL=C awk \
    -v moe="$moe" -v W="$W" -v E="$E" -v S="$S" -v L="$L" \
    -v kv="$kv" -v kvq4="$kvq4" -v idx="$idx" -v rs="$rs" -v attn="$attn" \
    -v ctx="$ctx" -v mtp="$mtp" -v ngram="$ngram" -v ram="$ram_mib" -v bytes="$file_bytes" \
    -v lw_s="$lw" -v ex_s="$ex" -v out="$out" -v mtpw="$mtpw" -v emb="$emb" -v pad="$pad" \
    -v fixed_order="$([[ -n $devices ]] && echo 1 || echo 0)" -v dev0="${gpu_dev[0]}" '
    function floor_num(x, i) { i = int(x); return i - (x < i) }
    function ceil_num(x, i) { i = int(x); return i + (x > i) }
    function round_even(x, i, d) {
        i = floor_num(x); d = x - i
        if (d < 0.5) return i
        if (d > 0.5) return i + 1
        return (i % 2 == 0) ? i : i + 1
    }
    function min(a, b) { return a < b ? a : b }
    function max(a, b) { return a > b ? a : b }
    function env(name, value) { printf "ENV\t%s=%s\n", name, value }
    function expert_regex(first, last, i, result) {
        result = "blk[.]("
        for (i = first; i <= last; i++) result = result (i == first ? "" : "|") i
        return result ")[.]ffn_.*_exps"
    }
    # D168: peak VRAM of the process (MiB) on a card holding layers a..b-1 of a two-card Qwen4 at ub 1024;
    # the calibration is in serve.ps1 (Card-Need)
    function card_need(a, b, first, last, kvram, kram, mtpon, freev,   w, attnC, i, c, fixed) {
        w = 0; attnC = 0
        for (i = a; i < b; i++) { w += lw[i]; if (i % 4 == 3) attnC++ }
        if (last) w += out
        if (first && w + emb + 3072 <= freev) w += emb
        for (i = L - kram; kram > 0 && i < L; i++) w -= ex[i]
        w *= pad
        c = rs + ctxK * idx * (b - a) / L
        if (!kvram) c += ctxK * (kv / attn) * attnC
        # D169: ngram-v2 on Qwen4 (64-row verify, replay rollback of 63 tokens): +102 / +55 MiB per card at L3
        # without MTP, +108 / +136 with it; planned as 140 (serve.ps1)
        fixed = 65 + 495 + (kvram ? 261 : 157) + (ngram ? 140 : 0)
        if (kram > 0) fixed += 1.06 * ex[L - 1] + kram * S
        if (last && mtpon) { w += mtpw; fixed += 673 + ctxK * (kvram ? 0.27 : 1.27) }
        return w + c + fixed
    }
    # the layer split (and without --devices the card order) that leaves the most room on the tighter card;
    # kvfirst: only the attention KV of the first card goes to RAM
    function find_split(kvram, kram, mtpon, kvfirst,   o, g0, g1, n0, need0, need1, spare, have) {
        if (mtpon) {
            # R173 section 3v (see serve.ps1): keep the split without MTP when MTP still fits next to it
            find_split(kvram, kram, 0, kvfirst)
            need1 = card_need(best_n0, L, 0, 1, kvram, kram, 1, free[best_g1])
            spare = min(limit[best_g0] - best_need0, limit[best_g1] - need1)
            if (spare >= 0) { best_spare = spare; best_need1 = need1; return }
        }
        have = 0
        for (o = 0; o < (fixed_order ? 1 : 2); o++) {
            g0 = o ? 2 : 1; g1 = o ? 1 : 2
            for (n0 = 1; n0 <= L - max(1, kram); n0++) {
                need0 = card_need(0, n0, 1, 0, kvram || kvfirst, 0, 0, free[g0])
                need1 = card_need(n0, L, 0, 1, kvram, kram, mtpon, free[g1])
                spare = min(limit[g0] - need0, limit[g1] - need1)
                if (!have || spare > best_spare) {
                    have = 1; best_spare = spare; best_g0 = g0; best_g1 = g1; best_n0 = n0
                    best_need0 = need0; best_need1 = need1
                }
            }
        }
    }
    # tiers: everything in VRAM, then the attention KV of the first card in RAM, then all of it, then k expert layers of
    # the last card in RAM (the first-card tier: R173 section 3n, see serve.ps1)
    function find_plan(mtpon,   k) {
        plan_kvram = 0; plan_kvfirst = 0; plan_k = 0
        find_split(0, 0, mtpon, 0); plan_rank = 0; if (best_spare >= 0) return
        plan_kvfirst = 1
        find_split(0, 0, mtpon, 1); plan_rank = 0.5; if (best_spare >= 0) return
        plan_kvfirst = 0; plan_kvram = 1
        find_split(1, 0, mtpon, 0); plan_rank = 1; if (best_spare >= 0) return
        plan_rank = 2
        for (k = 1; k <= L / 2; k++) { plan_k = k; find_split(1, k, mtpon, 0); if (best_spare >= 0) return }
        plan_rank = 3
    }
    # one card: expert layers in VRAM, then RAM up to the pinned cap, the rest on disk; mtpC = what MTP takes
    function one_plan(mtpC,   fixed, pinCap) {
        # V174 / 2026-12-20: -1.5 MiB per 1K for the retired pool mask, +4 per 1K above 128K (see serve.ps1)
        fixed = dense + L * S + 37 + ctxK * idx + 2950 - 1.5 * ctxK + 4 * max(0, ctxK - 128) + mtpC
        one_need = fixed + 400
        vram_layers = floor_num((free[1] - 400 - fixed) / (E - S))
        if (vram_layers < 0) return
        vram_layers = min(vram_layers, L)
        # V174 fix 5: the host compute buffer (66 MiB at ub 4096) and, with layers on disk, the
        # pinned disk ring (2 x 224 MiB) and the decode staging (~0.31 E) share the pinned budget
        pinCap = 0.44 * ram - ctxK * kv - 70
        ram_layers = max(0, min(L - vram_layers, floor_num(pinCap / E)))
        if (L - vram_layers - ram_layers > 0) {
            pinCap -= 448 + ceil_num(0.31 * E)
            ram_layers = max(0, min(L - vram_layers, floor_num(pinCap / E)))
        }
        disk_layers = L - vram_layers - ram_layers
    }
    # Linux reports what is really free, so both cards get the same allowance. On Windows serve.ps1 lets the
    # first card go past the WDDM budget (measured safe) and keeps the last one, which holds the output layer,
    # inside it.
    { free[++n] = $1; limit[n] = $1 - 350 }
    END {
        ctxK = ctx / 1024.0; tier = "full"; kvtype = "f8_e4m3"
        batch = 8192; ubatch = 1024
        env("GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM", "1")
        if (moe) {
            mtpCost = 0
            if (n > 2) {
                print "ERROR\tQwen4 plans cover one or two cards; pick two with --devices"
            } else if (n == 2) {
                nl = split(lw_s, t, " "); for (i = 1; i <= nl; i++) lw[i - 1] = t[i]
                nl = split(ex_s, t, " "); for (i = 1; i <= nl; i++) ex[i - 1] = t[i]
                if (mtp) { find_plan(1); rank1 = plan_rank; k1 = plan_k }
                find_plan(0)
                if (mtp && (rank1 > plan_rank || k1 > plan_k)) {
                    # D168, Q6 on 2x16 GB: with 5 expert layers in RAM for MTP, 1632 / 86 t/s against 4780 / 103 without
                    mtp = 0; print "NOMTP\t1"
                    printf "NOTE\tMTP is off: its block and draft buffers (~%d MiB) do not fit next to this model; with KV or experts moved to RAM for it, prompt reading drops ~3x\n", mtpw + 673 + ctxK * 1.27
                } else if (mtp) {
                    find_plan(1)
                }
                if (ngram) {
                    # D169: ngram-v2 costs ~140 MiB per card. Where that is what moves layers or the KV cache
                    # to RAM, the drafts are not worth the plan below
                    rank1 = plan_rank; k1 = plan_k
                    ngram = 0; find_plan(mtp)
                    if (plan_rank < rank1 || (plan_rank == rank1 && plan_k < k1)) {
                        print "NONGRAM\t1"
                        print "NOTE\tngram is off: its buffers (~140 MiB per card) would move the layers or the KV cache to RAM, which costs more than the drafts give"
                    } else {
                        ngram = 1; find_plan(mtp)
                    }
                }
                printf "ORDER\t%d %d\n", best_g0 - 1, best_g1 - 1
                printf "TS\t%d\nTS\t%d\n", best_n0, L + 2 - best_n0
                if (plan_kvram) { env("LLAMA_VK_KV_HOST_LAYERS", attn); env("LLAMA_VK_KV_HOST_DIRECT", "1") }
                else if (plan_kvfirst) {
                    attn0 = 0; for (i = 0; i < best_n0; i++) if (i % 4 == 3) attn0++
                    env("LLAMA_VK_KV_HOST_LAYERS", attn0); env("LLAMA_VK_KV_HOST_POSITION", "first")
                    env("LLAMA_VK_KV_HOST_DIRECT", "1")
                }
                if (plan_k > 0) {
                    env("LLAMA_VK_EXPERTS_HOST", expert_regex(L - plan_k, L - 1))
                    env("GGML_VK_EXPERT_CACHE_SLOTS", "64")
                    tier = sprintf("experts (%d layers in RAM)", plan_k)
                } else if (plan_kvram) tier = "kv-ram"
                else if (plan_kvfirst) tier = "kv-ram (first card)"
                if (plan_rank == 3) printf "NOTE\teven with %d expert layers in RAM a card is %d MiB short: expect it to run slowly; lower --ctx\n", plan_k, -best_spare
                printf "CARD\t%d\tlayers 0-%d, peak ~%.0f MiB of %.0f\n", best_g0 - 1, best_n0 - 1, best_need0, limit[best_g0]
                printf "CARD\t%d\tlayers %d-%d + output%s, peak ~%.0f MiB of %.0f\n", best_g1 - 1, best_n0, L - 1, mtp ? " + MTP" : "", best_need1, limit[best_g1]
            } else {
                batch = 4096; ubatch = 4096
                env("LLAMA_VK_KV_HOST_LAYERS", attn)
                env("LLAMA_VK_KV_HOST_DIRECT", "1")
                # R173 section 3l: a ROCm build keeps freed VRAM in the HIP resource cache and makes its decode
                # cache of the host KV after the prompt; 60 slots leave the room for it (see serve.ps1)
                env("GGML_VK_EXPERT_CACHE_SLOTS", dev0 ~ /^ROCm/ ? "60" : "64")
                # V174: keep the prompt compute buffer between prompts (Vulkan only; see serve.ps1)
                if (dev0 !~ /^ROCm/) env("LLAMA_TG_DROP_PP_SCHED", "0")
                dense = W - L * E
                one_plan(0)
                if (vram_layers < 0) {
                    printf "TOO_SMALL\t%.0f\n", round_even(one_need)
                } else {
                    if (mtp) {
                        # D164 (32 GB): where the MTP block (the KV in RAM: 0.27 MiB per 1K) puts expert layers on
                        # disk, Qwen4 wrote slower with MTP than without; with none on disk it pays (D169 section 16)
                        v0 = vram_layers; r0 = ram_layers; d0 = disk_layers
                        one_plan(mtpw + 673 + 0.27 * ctxK)
                        if (vram_layers < 0 || disk_layers > 0) {
                            vram_layers = v0; ram_layers = r0; disk_layers = d0
                            mtp = 0; print "NOMTP\t1"
                            print "NOTE\tMTP is off: on this card its block would move expert layers to disk, and Qwen4 wrote slower with it than without (D164)"
                        }
                    }
                    if (ram_layers > 0) env("LLAMA_VK_EXPERTS_HOST", expert_regex(0, ram_layers - 1))
                    if (disk_layers > 0) {
                        env("LLAMA_VK_EXPERTS_DISK", expert_regex(ram_layers, ram_layers + disk_layers - 1))
                        printf "NOTE\texperts of %d layers are read from disk; for Q3_K/Q6_K tensors the first start writes a padded copy (up to ~%d GB) into <model>.vkpad next to the model\n", disk_layers, ceil_num(disk_layers * E / 1024)
                    }
                    tier = sprintf("experts: %d layers in VRAM, %d in RAM, %d on disk", vram_layers, ram_layers, disk_layers)
                    print "TS\t1"
                }
            }
        } else {
            W = round_even(bytes / 1048576 * 0.937)
            budget = -W
            # D171: with ngram-v2 the dense model rolls its drafts back by replay too, and the recurrent buffer
            # holds the inputs of 64 pending tokens: 367 MiB over both cards against 150
            rsCard = ngram ? 190 : rs
            for (i = 1; i <= n; i++) budget += free[i] - 400 - rsCard - 130
            needF8 = ctxK * kv; needQ4 = ctxK * kvq4
            if (mtp && budget < needQ4 + 300) {
                # D164: with the KV in RAM, MTP was slower than plain decode at a 64K prompt
                mtp = 0; print "NOMTP\t1"
                print "NOTE\tMTP is off: with it the KV would not fit on the GPU, and MTP with the KV in RAM was slower than without; lower --ctx to use MTP"
            }
            # D169: ngram-v2 reserves the decode scheduler for its 64-row verify and parks the verify and decode
            # graphs. D171: next to MTP too, now that qwen35 rolls long drafts back by replay
            if (ngram) budget -= n * (mtp ? 150 : 100)
            if (mtp) {
                tail = (ctx >= 98304) ? 12 : 8
                needF8 += ctxK * 2 * tail + 300
                needQ4 += 300
            }
            if (budget >= needF8) {
                tier = "full"
            } else if (budget >= needQ4) {
                tier = "full, q4_0 KV"; kvtype = "q4_0"
                print "NOTE\tq4_0 KV keeps the whole context on the GPU (decode 3x faster than KV in RAM); lower --ctx for f8 KV"
            } else {
                h = min(attn, ceil_num((needF8 - budget) / (needF8 / attn)))
                env("LLAMA_VK_KV_HOST_LAYERS", h)
                env("LLAMA_VK_KV_HOST_DIRECT", "1")
                tier = sprintf("kv-ram (%d of %d KV layers in RAM)", h, attn)
                print "NOTE\tdecode reads the RAM-resident KV over PCIe on every token; a smaller --ctx keeps it on the GPU"
            }
            for (i = 1; i <= n; i++) printf "TS\t%.0f\n", n >= 2 ? max(1, free[i] - 1000) : 1
        }
        printf "TIER\t%s\nKVTYPE\t%s\nBATCH\t%d\nUBATCH\t%d\n", tier, kvtype, batch, ubatch
    }
') || die 'failed to calculate the memory plan'

env_names=(); env_values=(); env_count=0
splits=(); split_count=0; notes=(); card_lines=(); plan_order=''
while IFS=$'\t' read -r key value; do
    case $key in
        ORDER) plan_order=$value ;;
        CARD) card_lines+=("${gpu_dev[${value%%$'\t'*}]}: ${value#*$'\t'}") ;;
        ENV) env_names[env_count]=${value%%=*}; env_values[env_count]=${value#*=}; env_count=$((env_count + 1)) ;;
        TS) splits[split_count]=$value; split_count=$((split_count + 1)) ;;
        NOTE) notes+=("$value") ;;
        TIER) tier=$value ;;
        KVTYPE) kv_type=$value ;;
        BATCH) batch=$value ;;
        UBATCH) ubatch=$value ;;
        NOMTP) mtp=0 ;;
        NONGRAM) ngram=0 ;;
        TOO_SMALL) die "this card has ${gpu_free[0]} MiB free; $name needs at least $value MiB" ;;
        ERROR) die "$value" ;;
    esac
done <<< "$plan"
if [[ $plan_order == '1 0' ]]; then
    # the plan puts the second card first (D168: the card that also holds a desktop takes the lighter part)
    gpu_dev=("${gpu_dev[1]}" "${gpu_dev[0]}"); gpu_name=("${gpu_name[1]}" "${gpu_name[0]}")
    gpu_total=("${gpu_total[1]}" "${gpu_total[0]}"); gpu_free=("${gpu_free[1]}" "${gpu_free[0]}")
fi

dev_list=$(IFS=,; printf '%s' "${gpu_dev[*]}")
split_list=$(IFS=,; printf '%s' "${splits[*]}")
args=(-m "$file" -c "$ctx" -fa on -ctk "$kv_type" -ctv "$kv_type" -ngl 999
      -dev "$dev_list" -sm layer -ts "$split_list" -b "$batch" -ub "$ubatch"
      -t "$threads" -np 1 -fit off --jinja --host "$listen" --port "$port")
for ((i=0; i<env_count; i++)); do
    case ${env_names[i]} in
        LLAMA_VK_EXPERTS_HOST|LLAMA_VK_EXPERTS_DISK)
            # the server keeps finished prompts in RAM (8 GiB by default); leave that RAM to pinned experts and file cache
            args+=(--cache-ram 2048)
            # pinned experts and the PLE table (10.7 GB for Q4) do not fit in RAM together: stream the table (D160)
            env_names[env_count]=LLAMA_PLE_STREAM; env_values[env_count]=1; env_count=$((env_count + 1))
            break ;;
    esac
done
# D169: ngram-v2 drafts what the conversation already holds (an agent rewriting a file): the longest exact match
# of the last 12+ tokens, drafts of up to 63 tokens, re-anchored after each edit. Qwen4 Q4 on 2 cards, file edits:
# 391 t/s alone (117 without drafts), 448 next to MTP (191 with MTP alone); prose unchanged. Qwen3.8 drafts at
# most the MTP depth next to MTP (no replay rollback for qwen35).
# Not with experts in RAM or on disk and no MTP: a long draft is verified as one batch, which streams every
# RAM-resident expert layer over PCIe; one rejected draft cost Q6 on one card 2.2 s (64K: 59.6 -> 39.5 tok/s).
# Next to MTP with experts in RAM the drafts are capped at the MTP depth and use the expert cache like decode.
experts_out=0
for ((i=0; i<env_count; i++)); do
    case ${env_names[i]} in
        LLAMA_VK_EXPERTS_HOST|LLAMA_VK_EXPERTS_DISK) experts_out=1; break ;;
    esac
done
ngram_label=''
if ((ngram && experts_out && !mtp)); then
    ngram=0
    notes+=('ngram is off: with experts in RAM a rejected draft streams them over PCIe')
fi
spec_types=''
if ((ngram)); then spec_types=ngram-v2; ngram_label=', ngram-v2'; fi
if ((mtp)); then spec_types=${spec_types:+$spec_types,}draft-mtp; fi
if [[ -n $spec_types ]]; then args+=(--spec-type "$spec_types"); fi
if ((mtp)); then
    draft_n=2; if (( ! moe )); then draft_n=3; fi
    args+=(--spec-draft-n-max "$draft_n")
    if ((ngram && experts_out)); then
        args+=(--spec-ngram-v2-n-max "$draft_n")
        ngram_label=", ngram-v2 (drafts of up to $draft_n tokens: experts in RAM)"
    fi
fi
args+=("${extra[@]+"${extra[@]}"}")

printf 'model : %s  (%s)\n' "$name" "$file"
for ((i=0; i<gpu_count; i++)); do
    printf 'GPU   : %s %s: %s MiB, %s MiB free\n' "${gpu_dev[i]}" "${gpu_name[i]}" "${gpu_total[i]}" "${gpu_free[i]}"
done
for card in "${card_lines[@]+"${card_lines[@]}"}"; do printf 'split : %s\n' "$card"; done
printf 'RAM   : %s MiB, threads %s\n' "$ram_mib" "$threads"
mtp_label=''; if ((mtp)); then mtp_label=', MTP'; fi
mtp_label+=$ngram_label
printf 'plan  : %s, context %s, KV %s%s\n' "$tier" "$ctx" "$kv_type" "$mtp_label"
for note in "${notes[@]+"${notes[@]}"}"; do printf 'note  : %s\n' "$note"; done
printf '\n'
for ((i=0; i<env_count; i++)); do printf "export %s='%s'\n" "${env_names[i]}" "${env_values[i]}"; done
printf '%q' "$bin"; printf ' %q' "${args[@]}"; printf '\n\n'
((dry_run)) && exit 0

for ((i=0; i<env_count; i++)); do export "${env_names[i]}=${env_values[i]}"; done
printf "starting; open http://%s:%s when it says 'server is listening'\n" "$listen" "$port"
exec "$bin" "${args[@]}"
