#!/usr/bin/env bash
# ops/spark/dagger_round.sh ROUND STAGE...: a DAgger round on the Spark, one stage at a time (ops/spark/dagger.py has
# the design). Exploratory, outside the pre-registered plan. Run it in tmux from a clean clone of this branch.
#   ROUND  smoke | small | full   (sizes below; `full` adds the router_hist half to `small`'s cascader_hist half)
#   STAGE  setup collect sample label train eval analyse   (in this order; each resumes where it stopped)
# Folders: the Spark root is DG_ROOT (default ~/work/vlar-data/dagger/spark-root, its own, so nothing of the baseline
# root is touched); work under $DG_ROOT/var/phase0/dagger/<ROUND>/; collection and evaluation outputs where the
# evaluation loop puts them, $DG_ROOT/var/phase0/eval/<phase>/. Inputs read, never written: the sealed round 1
# folder (collectors, records view, training, live results), the Phase 1 handoff, the baseline root's X-VLA alone.
# Every stage appends {stage, round, exit, start, end, seconds} to <work>/stages.jsonl.
# GPU stages (collect, label, eval) refuse to start unless the Spark is idle (no vlar containers, ports 8777-8779
# free, no vlar-base tmux session) and before 2026-12-01T06:59:00Z (Nov 30 23:59 MST).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "${HERE}/../.." && pwd)"
ROUND="${1:?round: smoke, small or full}"; shift
V="${DG_DATA:-$HOME/work/vlar-data}"; SEALED="${V}/sealed"; HANDOFF="${V}/phase1-handoff/part1"
export VLAR_SPARK_ROOT="${DG_ROOT:-${V}/dagger/spark-root}"
export VLAR_SPARK_VLAR_TRAIN="${SEALED}/code/cascader-2x2-77516ae/src/vlar_train"
P0D="${VLAR_SPARK_ROOT}/var/phase0"; W="${P0D}/dagger/${ROUND}"; E="${P0D}/eval"
R1_EVAL="${SEALED}/spark-root/var/phase0/eval"; R1_TRAIN="${SEALED}/train"; XVLA="${V}/spark/var/phase0/eval/xvla_only"
VIEW1="${SEALED}/records-view"
P1_MAPS=(vla-router/phase1a/plan/labels.json vla-router/phase1b/plan/labels.json vla-router/phase1f/plan/labels.json)
DEADLINE=2026-12-01T06:59:00Z

# ---- sizes. A half is (tag, collector, initial states); §9 and amendment 78 (7): cascader_hist odd, router_hist even.
case "${ROUND}" in
  smoke) HALVES=("smoke_ch cascader_hist 1-3:2"); TASKS=0-1; PER_TASK=2; DECIDERS=cascader_hist; EVAL_FOLDS=0-1; EVAL_INITS=0-1
         LABEL_TAGS=(smoke_ch); SHARDS=4 ;;
  small) HALVES=("small_ch cascader_hist 1-49:2"); TASKS=0-9; PER_TASK=32; DECIDERS=cascader_hist; EVAL_FOLDS=0-9; EVAL_INITS=0-49
         LABEL_TAGS=(small_ch); SHARDS=8 ;;
  full)  HALVES=("full_rh router_hist 0-48:2"); TASKS=0-9; PER_TASK=32; DECIDERS=router_hist,cascader_hist; EVAL_FOLDS=0-9
         EVAL_INITS=0-49; LABEL_TAGS=(small_ch full_rh); SHARDS=8 ;;   # the cascader_hist half is small's
  *) echo "unknown round ${ROUND}"; exit 2 ;;
esac
mkdir -p "${W}/logs"
IMG="vlar-sim:$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["commit"])' "${V}/etc/image-digests.json")"
CPU=(docker run --rm --cpus 4 --user "$(id -u):$(id -g)" --network none -e OMP_NUM_THREADS=4 -e MKL_NUM_THREADS=4
     -e CUDA_VISIBLE_DEVICES= -e VLAR_CALIBRATION="${VLAR_SPARK_ROOT}/etc/calibration/calibration.yaml"
     -v "${VLAR_SPARK_ROOT}:${VLAR_SPARK_ROOT}" -v "${SEALED}:${SEALED}:ro" -v "${HANDOFF}:/data:ro"
     -v "${V}/spark/var/phase0/eval:${V}/spark/var/phase0/eval:ro"
     -v "${VLAR_SPARK_VLAR_TRAIN}:/opt/vla-router/src/vlar_train:ro" -v "${REPO}/ops/spark:/spark:ro"
     -e PYTHONPATH=/spark:/opt/vla-router/src -w /tmp "${IMG}")

say() { echo "$(date -u +%FT%TZ) [${ROUND}] $*"; }
idle() {
  # model servers or the gate of any session; CPU-only containers of other sessions (--network none) are allowed
  if docker ps --format '{{.Names}}' | grep -qE '^vlar-(xvla|pi05|pi05-gate)$'; then echo "model servers running: $(docker ps --format '{{.Names}}' | tr '\n' ' ')"; return 1; fi
  local c; for c in $(docker ps -q); do
    [[ "$(docker inspect -f '{{len .HostConfig.DeviceRequests}}' "${c}")" == 0 ]] || { echo "container ${c} uses the GPU"; return 1; }
  done
  if ss -ltn | grep -qE ':(8777|8778|8779)\b'; then echo "a port in 8777-8779 is in use"; return 1; fi
  if tmux has-session -t vlar-base 2>/dev/null; then echo "tmux session vlar-base exists"; return 1; fi
}
gpu_ok() {
  local why; why="$(idle)" || { say "refused: the Spark is not idle (${why})"; return 1; }
  [[ "$(date -u +%s)" -lt "$(date -u -d "${DEADLINE}" +%s)" ]] || { say "refused: no new GPU run after ${DEADLINE}"; return 1; }
  [[ -z "$(git -C "${REPO}" status --porcelain)" ]] || { say "refused: the clone has uncommitted changes"; return 1; }
}
record() {   # record STAGE RC T0
  python3 -c 'import json,sys; print(json.dumps({"stage": sys.argv[1], "round": sys.argv[2], "exit": int(sys.argv[3]), "start": int(sys.argv[4]), "end": int(sys.argv[5]), "seconds": int(sys.argv[5]) - int(sys.argv[4]), "commit": sys.argv[6]}))' \
    "$1" "${ROUND}" "$2" "$3" "$(date -u +%s)" "$(git -C "${REPO}" rev-parse --short HEAD)" >> "${W}/stages.jsonl"
}

st_setup() {   # the Spark root: calibration copied from the sealed root, images and weights by steps 010 and 020
  mkdir -p "${VLAR_SPARK_ROOT}/etc" "${P0D}/dagger/collectors"
  [[ -s "${VLAR_SPARK_ROOT}/etc/calibration/calibration.yaml" ]] || cp -a "${SEALED}/spark-root/etc/calibration" "${VLAR_SPARK_ROOT}/etc/"
  for d in router_hist cascader_hist; do
    [[ -d "${P0D}/dagger/collectors/${d}" ]] || cp -a "${SEALED}/collectors/collectors/${d}" "${P0D}/dagger/collectors/${d}"
  done
  gpu_ok || return 3     # 010 checks the images on the GPU
  "${REPO}/ops/spark/run.sh" 010 020
}

st_collect() {
  gpu_ok || return 3
  local h tag coll inits
  for h in "${HALVES[@]}"; do
    read -r tag coll inits <<< "${h}"
    python3 "${HERE}/dagger.py" jobs-collect --collector-dir "${P0D}/dagger/collectors/${coll}" --tag "${tag}" \
      --inits "${inits}" --tasks "${TASKS}" --out "${W}/collect-${tag}.jsonl" || return 1
    EVAL_JOBS="${W}/collect-${tag}.jsonl" EVAL_LOOP_NAME="dagger_collect_${tag}" EVAL_SHARDS="${SHARDS}" \
      "${REPO}/ops/spark/run.sh" 690 || return 1
  done
}

st_sample() {
  local h tag coll inits
  for h in "${HALVES[@]}"; do
    read -r tag coll inits <<< "${h}"
    local L="${W}/labels_${tag}"
    [[ -s "${L}/plan/plan.json" ]] && { say "sample ${tag}: plan exists, kept"; continue; }
    "${CPU[@]}" python /spark/dagger.py plan --collection "${E}/dagger_decider_${tag}" --collection-phase "dagger_decider_${tag}" \
      --phase "dagger_${tag}" --out "${L}/plan" --per-task "${PER_TASK}" --collector "${coll}" || return 1
  done
}

st_label() {
  gpu_ok || return 3
  local h tag coll inits
  for h in "${HALVES[@]}"; do
    read -r tag coll inits <<< "${h}"
    [[ -s "${W}/labels_${tag}/dataset/README.md" ]] && { say "label ${tag}: dataset exists, kept"; continue; }
    DG_COLLECTION="${E}/dagger_decider_${tag}" DG_LABELS="${W}/labels_${tag}" DG_SHARDS="${SHARDS}" \
      DG_NOTE="DAgger branch dataset from the Spark (${tag})" "${REPO}/ops/spark/run.sh" 695 || return 1
  done
}

label_dir() {   # the labels folder of a tag (the cascader_hist half of `full` is small's)
  case "$1" in small_ch) echo "${P0D}/dagger/small/labels_small_ch" ;; *) echo "${W}/labels_$1" ;; esac
}

st_train() {   # CPU only: with the DAgger points (on a records view) and without (Phase 1 alone, round 1's inputs)
  local roots=("${VIEW1}") maps=() t
  for t in "${LABEL_TAGS[@]}"; do
    local L; L="$(label_dir "${t}")"
    [[ -s "${L}/dataset/README.md" ]] || { say "train: no dataset for ${t} in ${L}"; return 1; }
    roots+=("${L}/dataset"); maps+=("${L}/plan/labels.json")
  done
  python3 "${HERE}/dagger.py" view --out "${W}/view" "${roots[@]}" > "${W}/logs/view.json" || return 1
  local common=(--variants 2x2 --inclusion /data/handoff/final-tier-inclusion.json --deciders "${DECIDERS}" --seeds 5 --folds 0-9)
  if [[ ! -s "${W}/train_with/summary.json" ]]; then
    "${CPU[@]}" python -m vlar_train --records "${W}/view" --label-map "${P1_MAPS[@]/#//data/}" "${maps[@]}" \
      "${common[@]}" --out "${W}/train_with" > "${W}/logs/train_with.log" 2>&1 || return 1
  fi
  if [[ ! -s "${W}/train_without/summary.json" ]]; then
    "${CPU[@]}" python -m vlar_train --records "${VIEW1}" --label-map "${P1_MAPS[@]/#//data/}" \
      "${common[@]}" --out "${W}/train_without" > "${W}/logs/train_without.log" 2>&1 || return 1
  fi
  grep -E "^(points|label map|profile check|inclusion)" "${W}/logs/train_with.log"
}

st_eval() {    # the retrained (with) folds, each on its own test task, evaluation seeds, live time limit
  gpu_ok || return 3
  local d jobs="${W}/eval.jsonl"; : > "${jobs}"
  for d in ${DECIDERS//,/ }; do
    python3 "${HERE}/dagger.py" jobs-eval --train "${W}/train_with" --decider "${d}" --tag "dagger_${ROUND}_${d}" \
      --folds "${EVAL_FOLDS}" --inits "${EVAL_INITS}" --out "${W}/eval-${d}.jsonl" >/dev/null || return 1
    cat "${W}/eval-${d}.jsonl" >> "${jobs}"
  done
  EVAL_JOBS="${jobs}" EVAL_LOOP_NAME="dagger_eval_${ROUND}" EVAL_SHARDS="${SHARDS}" "${REPO}/ops/spark/run.sh" 690
}

st_analyse() {
  local d rc=0
  for d in ${DECIDERS//,/ }; do
    "${CPU[@]}" python /spark/dagger_analysis.py offline --with "${W}/train_with" --without "${W}/train_without" \
      --r1 "${R1_TRAIN}" --decider "${d}" --out "${W}/analysis/offline-${d}.json" || rc=1
    if [[ "${ROUND}" == smoke ]]; then say "smoke: live analysis needs all 500 pairs, skipped"; continue; fi
    "${CPU[@]}" python /spark/dagger_analysis.py live --post "${E}" --post-tag "dagger_${ROUND}_${d}" --r1 "${R1_EVAL}" \
      --r1-tag "${d}" --xvla "${XVLA}" --decider "${d}" --out "${W}/analysis/live-${d}.json" || rc=1
  done
  return "${rc}"
}

for s in "$@"; do
  declare -F "st_${s}" >/dev/null || { say "unknown stage ${s}"; exit 2; }
  t0="$(date -u +%s)"; say "stage ${s}: start"
  "st_${s}" 2>&1 | tee -a "${W}/logs/${s}.log"; rc="${PIPESTATUS[0]}"
  record "${s}" "${rc}" "${t0}"; say "stage ${s}: exit ${rc}, $(( $(date -u +%s) - t0 )) s"
  (( rc == 0 )) || exit "${rc}"
done
