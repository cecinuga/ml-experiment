#!/usr/bin/env bash
# Factorial evaluation of the multi-band transfer: scripts/stylize.py runs once for every
# (bands, alpha) pair of a settings JSON, each pair in its own folder, then the scores are gathered
# in one table. Run it from the STWM folder, like the other scripts.
set -uo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
stwm_dir="$(dirname "$here")"
stylize="$stwm_dir/scripts/stylize.py"
prog=".scripts/$(basename "$0")"

usage() {
    cat <<EOF
Run stylize.py for every (bands, alpha) pair in a settings JSON, one folder per pair, and gather the scores.

usage: $prog --out DIR [--python CMD] [--resume] [--dry-run]
       $(printf '%*s' ${#prog} '') SETTINGS VIDEO PAINTING [-- STYLIZE_OPTION ...]

  $prog --out outputs/factorial .scripts/factorrial-bands-alpha-evaluation.json \\
      ../datasets/davis/test/videos/davis-paragliding.avi ../datasets/davis/test/paintings/aic-25749.jpg
  $prog --out DIR SETTINGS VIDEO PAINTING --dry-run      # print the stylize.py commands, run nothing
  $prog --out DIR SETTINGS VIDEO PAINTING --resume       # skip the pairs that already finished
  $prog --out DIR SETTINGS VIDEO PAINTING -- --max-frames 120 --device cuda

inputs:
  SETTINGS          JSON file {"bands": [[SIGMA, ...], ...], "alpha": [A, ...]}: each list in "bands" is one
                    --bands setting, each value in "alpha" one --alpha (required)
  VIDEO             the video to stylise, stylize.py --video (required)
  PAINTING          the style image, stylize.py --style (required)

output:
  --out DIR         folder for the results: one subfolder per pair (e.g. bands-0-2-8__alpha-0.6) with
                    stylize.py's files and its log, summary.csv with every pair's scores, and a copy of
                    SETTINGS as settings.json (required)

running:
  --python CMD      command that runs stylize.py (default: uv run --project <the STWM folder>)
  --resume          skip a pair whose scores file is already in its folder (default: off, every pair runs)
  --dry-run         print the stylize.py commands and exit (default: off)
  -- OPTION ...     everything after -- goes to every stylize.py run, e.g. --ckpt, --size, --max-frames,
                    --device (default: none, stylize.py's own defaults)
  -h, --help        show this help and exit
EOF
}

die_usage() {  # argparse-style error: exit status 2
    echo "usage: $prog --out DIR [--python CMD] [--resume] [--dry-run] SETTINGS VIDEO PAINTING [-- STYLIZE_OPTION ...]" >&2
    echo "$prog: error: $1" >&2
    exit 2
}

duration() { printf '%dm%02ds' $(($1 / 60)) $(($1 % 60)); }

# ------------------------------------------------------------------------------------------ arguments
out="" python_cmd="" resume=0 dry_run=0
positional=() passthrough=()
while (($#)); do
    case "$1" in
        -h | --help) usage; exit 0 ;;
        --out) (($# >= 2)) || die_usage "--out needs a folder"; out="$2"; shift 2 ;;
        --out=*) out="${1#*=}"; shift ;;
        --python) (($# >= 2)) || die_usage "--python needs a command"; python_cmd="$2"; shift 2 ;;
        --python=*) python_cmd="${1#*=}"; shift ;;
        --resume) resume=1; shift ;;
        --dry-run) dry_run=1; shift ;;
        --) shift; passthrough=("$@"); break ;;
        -*) die_usage "unknown option $1 (options for stylize.py go after --)" ;;
        *) positional+=("$1"); shift ;;
    esac
done

[[ -n "$out" ]] || die_usage "--out DIR is required"
((${#positional[@]} == 3)) || die_usage "expected SETTINGS VIDEO PAINTING, got ${#positional[@]} argument(s)"
settings="${positional[0]}" video="${positional[1]}" painting="${positional[2]}"
for f in "$settings" "$video" "$painting"; do
    [[ -f "$f" ]] || die_usage "no such file: $f"
done
for arg in "${passthrough[@]}"; do
    case "${arg%%=*}" in
        --video | --style | --out | --alpha | --lam | --rho | --sweep | --bands)
            die_usage "stylize.py's ${arg%%=*} is set by this script: remove it after --" ;;
    esac
done
command -v python3 >/dev/null || die_usage "python3 not found: it reads SETTINGS and writes summary.csv"

if [[ -n "$python_cmd" ]]; then
    read -r -a runner <<<"$python_cmd"
else
    runner=(uv run --project "$stwm_dir")
fi
if ((!dry_run)) && ! command -v "${runner[0]}" >/dev/null; then
    die_usage "${runner[0]} not found: install uv, or pass --python with a Python that has STWM's dependencies"
fi

# ------------------------------------------------------------------- settings -> one line per pair
# Each line: folder name, the sorted blur sigmas (space-separated), alpha. Everything is checked
# here, before the first run, so a typo fails in a second and not after hours of stylising.
plan="$(python3 - "$settings" <<'PY'
import json, math, sys

path = sys.argv[1]
def fail(msg):
    sys.exit(f"{path}: {msg}")
def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)

try:
    with open(path) as f:
        s = json.load(f)
except (OSError, ValueError) as e:
    fail(f"not a readable JSON file ({e})")
if not isinstance(s, dict):
    fail('expected an object {"bands": [[SIGMA, ...], ...], "alpha": [A, ...]}')
if set(s) != {"bands", "alpha"}:
    fail(f'expected exactly the keys "bands" and "alpha", got {sorted(s)}')

bands, alphas = s["bands"], s["alpha"]
if not isinstance(bands, list) or not bands:
    fail('"bands" must be a non-empty list of lists, e.g. [[0], [0, 2, 8]]')
g = lambda x: f"{x:g}"  # how numbers appear in folder names and in stylize.py's file names
seen = set()
for i, b in enumerate(bands):
    if not isinstance(b, list) or not b or not all(is_num(x) for x in b):
        fail(f'"bands"[{i}] must be a non-empty list of numbers (blur sigmas in px), got {b!r}; use [0] for no split')
    if min(b) < 0 or len(set(b)) < len(b):
        fail(f'"bands"[{i}]: sigmas must be >= 0 and appear once each, got {b}')
    key = tuple(map(g, sorted(b)))
    if key in seen:
        fail(f'"bands"[{i}] {b} repeats an earlier setting (order does not matter)')
    seen.add(key)
if not isinstance(alphas, list) or not alphas or not all(is_num(a) for a in alphas):
    fail(f'"alpha" must be a non-empty list of numbers, got {alphas!r}')
if len(set(map(g, alphas))) < len(alphas):
    fail(f'"alpha" repeats a value: {alphas}')

for b in bands:
    sig = sorted(b)
    for a in alphas:
        print(f"bands-{'-'.join(map(g, sig))}__alpha-{g(a)}\t{' '.join(map(g, sig))}\t{g(a)}")
PY
)" || exit 2

names=() sigmas=() alphas=()
while IFS=$'\t' read -r n b a; do
    names+=("$n") sigmas+=("$b") alphas+=("$a")
done <<<"$plan"
total=${#names[@]}

# stylize.py names its files VIDEO__STYLE__b<sigmas>__..., so each pair's scores file is known in advance.
vstem="$(basename "$video")" pstem="$(basename "$painting")"
vstem="${vstem%.*}" pstem="${pstem%.*}"
scores_file() { echo "$out/${names[$1]}/${vstem}__${pstem}__b${sigmas[$1]// /-}__scores.json"; }

# ------------------------------------------------------------------------------------------- runs
n_bands=$(printf '%s\n' "${sigmas[@]}" | sort -u | wc -l)
echo "$total runs ($n_bands bands settings x $((total / n_bands)) alphas) -> $out"
echo "video $video | painting $painting${passthrough[*]:+ | stylize.py options: ${passthrough[*]}}"

if ((!dry_run)); then
    mkdir -p "$out"
    [[ "$settings" -ef "$out/settings.json" ]] || cp "$settings" "$out/settings.json"
fi
trap 'echo; echo "interrupted: rerun with --resume to skip the pairs that finished" >&2; exit 130' INT

failed=() skipped=0 t_all=$SECONDS
for i in "${!names[@]}"; do
    dir="$out/${names[i]}"
    read -r -a sig <<<"${sigmas[i]}"
    cmd=("${runner[@]}" "$stylize" --video "$video" --style "$painting" --out "$dir"
         --bands "${sig[@]}" --alpha "${alphas[i]}" "${passthrough[@]}")
    tag="[$((i + 1))/$total] ${names[i]}"

    if ((dry_run)); then
        printf '%q ' "${cmd[@]}"; echo
        continue
    fi
    if ((resume)) && [[ -f "$(scores_file "$i")" ]]; then
        echo "$tag: already done, skipped (--resume)"
        skipped=$((skipped + 1))
        continue
    fi

    mkdir -p "$dir"
    echo "$tag: running, log in $dir/stylize.log"
    t=$SECONDS
    "${cmd[@]}" 2>&1 | tee "$dir/stylize.log"
    status=${PIPESTATUS[0]}
    if ((status == 0)); then
        echo "$tag: done in $(duration $((SECONDS - t)))"
    else
        echo "$tag: FAILED (exit $status), see $dir/stylize.log" >&2
        failed+=("${names[i]}")
    fi
done
((dry_run)) && exit 0

# ---------------------------------------------------------------------------------------- summary
rows=()
for i in "${!names[@]}"; do
    rows+=("${names[i]}"$'\t'"${sigmas[i]}"$'\t'"${alphas[i]}"$'\t'"$(scores_file "$i")")
done
python3 - "$out/summary.csv" "${rows[@]}" <<'PY'
import csv, json, os, sys

FLICKER_MAX, EDGES_MIN = 1.3, 0.5  # the evaluate gates (README, "Gates")
out_csv, rows = sys.argv[1], []
for line in sys.argv[2:]:
    folder, sigmas, alpha, path = line.split("\t")
    row = dict(bands=sigmas, alpha=alpha, folder=folder)
    if os.path.isfile(path):
        with open(path) as f:
            sc = next(iter(json.load(f).values()))  # one alpha per run, so one entry
        ok = sc["flicker_rel_warp"] <= FLICKER_MAX and sc["edge_corr"] >= EDGES_MIN
        row.update(flicker=f"{sc['flicker_rel_warp']:.3f}", edges_kept=f"{sc['edge_corr']:.3f}",
                   colour_closed=f"{sc['colour_distance_closed']:.3f}", latent_w2=f"{sc['latent_w2_full']:.3f}",
                   band_w2=" ".join(f"{w:.3f}" for w in sc.get("band_w2") or []), gates="pass" if ok else "FAIL")
    else:
        row["gates"] = "no scores"
    rows.append(row)

cols = ["bands", "alpha", "flicker", "edges_kept", "colour_closed", "latent_w2", "band_w2", "gates", "folder"]
with open(out_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols, restval="")
    w.writeheader()
    w.writerows(rows)

shown = cols[:6] + ["gates"]
width = {c: max(len(c), *(len(r.get(c, "")) for r in rows)) for c in shown}
print(f"\nflicker gate <= {FLICKER_MAX}, edges kept gate >= {EDGES_MIN}; colour_closed: higher = closer to the painting")
print("  ".join(c.ljust(width[c]) for c in shown).rstrip())
for r in rows:
    print("  ".join(r.get(c, "").ljust(width[c]) for c in shown).rstrip())
print(f"summary: {out_csv}")
PY

echo "$((total - skipped - ${#failed[@]})) done, $skipped skipped, ${#failed[@]} failed in $(duration $((SECONDS - t_all)))"
if ((${#failed[@]})); then
    printf 'failed: %s\n' "${failed[@]}" >&2
    exit 1
fi
