#!/usr/bin/env bash
# cap-seconds: 259200
# The Spark's evaluation loop: step 680's jobs, many of them, under ONE server and gate session (SPEC §10;
# ops/spark/evaluate.py, evalloop.py). Only server reuse differs from running step 680 once per job:
#   EVAL_JOBS      JSON-lines job list, one job per line: {"method": M, "tag": T, "args": "..."} (680's EVAL_METHOD,
#                  EVAL_TAG, EVAL_ARGS); validated by `evalloop.py jobs` (unknown method, bad tag, duplicate phase,
#                  a decider without --decider-dir and --min-members below 5 are refused)
#   EVAL_LOOP_NAME the loop's name (default: the job file's name);  EVAL_SHARDS (8);  EVAL_LIMIT (episodes per shard)
#   VLAR_SPARK_VLAR_TRAIN  vlar_train source to mount (decider jobs)
# Once: both production servers at the calibrated geometry, the π0.5 gate on 8779 (one /act in flight), its /info
# check and the gate startup check (gate_check.py). Per job, as step 680: `evaluate.py plan` (evaluation seed
# namespace, setup count 2) and `evaluate.py run` in N shards (refuses without the gate), output P0D/eval/<phase>/
# with results, records, shard logs, gate.jsonl (that job's window of the gate's log) and gate-check.json (a copy
# of the one startup check). Before and after every job the servers' /info and the gate's /info (gate on, one in
# flight) must answer and the three containers must run; every job must end with all its planned episodes.
# Loop folder P0D/eval/loop-<name>/: jobs.tsv, gate.jsonl (whole session), gate-check.json, done.list (phases
# completed, in order; a rerun skips them and resumes) and, on a failure, FAILED (the job and the reason): the loop
# stops at the first failing job, stops the servers and exits non-zero.
source /opt/vla-router/ops/vm/phase0/lib.sh
need_images
JF="${EVAL_JOBS:?JSON-lines job list}"; N="${EVAL_SHARDS:-8}"; E="${P0D}/eval"
LN="${EVAL_LOOP_NAME:-$(basename "${JF}" .jsonl)}"; LD="${E}/loop-${LN}"; mkdir -p "${LD}" "${E}/gate-obs"
python3 "${R}/ops/spark/evalloop.py" jobs "${JF}" > "${LD}/jobs.tsv" || fail "job list ${JF} refused (see above)"
if [[ -f "${LD}/FAILED" ]]; then echo "resuming after a failure: $(cat "${LD}/FAILED")"; mv "${LD}/FAILED" "${LD}/FAILED.$(date -u +%Y%m%dT%H%M%SZ)"; fi
CALF="${CAL_DIR}/calibration.yaml"
[[ -s "${CALF}" ]] || need_input "no frozen calibration file in ${CAL_DIR}"
EV=(-e VLAR_CALIBRATION="${CALF}" -v "${R}/ops/spark:/spark:ro")
[[ -n "${VLAR_SPARK_VLAR_TRAIN:-}" ]] && EV+=(-v "${VLAR_SPARK_VLAR_TRAIN}:/opt/vla-router/src/vlar_train:ro")
LIM=(); [[ -n "${EVAL_LIMIT:-}" ]] && LIM=(--limit "${EVAL_LIMIT}")
stop_all() { docker rm -f vlar-pi05-gate >/dev/null 2>&1; systemctl stop vlar-xvla vlar-pi05; }
stop_loop() { echo "$1" > "${LD}/FAILED"; stop_all; fail "evaluation loop stopped: $1 (completed: $(wc -l < "${LD}/done.list" 2>/dev/null || echo 0) jobs, ${LD}/done.list)"; }
healthy() {        # servers and gate answer, the gate is on, the three containers run
  local c; for c in vlar-xvla vlar-pi05 vlar-pi05-gate; do
    [[ "$(docker inspect -f '{{.State.Running}}' "${c}" 2>/dev/null)" == true ]] || { echo "container ${c} is not running"; return 1; }
  done
  curl -sf http://127.0.0.1:8777/info >/dev/null || { echo "X-VLA server not answering"; return 1; }
  curl -sf http://127.0.0.1:8778/info >/dev/null || { echo "π0.5 server not answering"; return 1; }
  curl -sf http://127.0.0.1:8779/info | python3 -c 'import json,sys; g=json.load(sys.stdin).get("gate") or {}; sys.exit(0 if g.get("mode")=="gate" and g.get("max_in_flight")==1 else 1)' \
    || { echo "the π0.5 gate is not on"; return 1; }
}
now() { python3 -c 'import time; print(f"{time.time():.6f}")'; }

[[ -s /etc/vlar/batching.env ]] || write_batching_env
source /etc/vlar/batching.env
systemctl start vlar-xvla vlar-pi05 || fail "model servers did not start"
wait_servers || { stop_all; fail "model servers not answering /info after 10 minutes"; }
docker run -d --rm --name vlar-pi05-gate --network host -v "${R}/ops/spark:/spark:ro" -v "${LD}:${LD}" \
  vlar-aarch64-base python3 /spark/pi05_gate.py --listen 8779 --backend 127.0.0.1:8778 --log "${LD}/gate.jsonl" >/dev/null
for _ in $(seq 1 30); do curl -sf http://127.0.0.1:8779/info | grep -q '"max_in_flight": 1' && break; sleep 2; done
healthy || { stop_all; fail "servers or gate not ready"; }
[[ -s "${E}/gate-obs/pi05_requests.json" ]] || docker run "${SIM_RUN[@]}" -e VLAR_CALIBRATION="${CALF}" "vlar-sim:${C}" \
  vlar-ops step2 capture --out "${E}/gate-obs" >/dev/null || { stop_all; fail "request capture failed"; }
docker run "${GPU_RUN[@]}" -v "${E}:${E}" -v "${R}/ops/spark:/spark:ro" "vlar-pi05:${C}" python /spark/gate_check.py \
  --obs "${E}/gate-obs" --max-batch "${VLAR_MAX_BATCH}" --out "${LD}/gate-check.json" | tail -n 1 \
  || { stop_all; fail "gate startup check failed (${LD}/gate-check.json)"; }

while IFS=$'\t' read -r -u 3 PH M TAG ARGS; do
  if grep -qxF "${PH}" "${LD}/done.list" 2>/dev/null; then echo "== ${PH}: done earlier, skipped"; continue; fi
  why="$(healthy)" || stop_loop "${PH}: before the job: ${why}"
  OUT="${E}/${PH}"; mkdir -p "${OUT}"; t0="$(now)"
  echo "== ${PH} ($(date -u +%FT%TZ))"
  # shellcheck disable=SC2086
  docker run "${SIM_RUN[@]}" "${EV[@]}" "vlar-sim:${C}" python /spark/evaluate.py plan --method "${M}" ${ARGS} \
    ${TAG:+--tag "${TAG}"} --out "${E}" | tail -n 1 | cut -c1-300 || stop_loop "${PH}: plan failed"
  [[ -s "${E}/${PH}-jobs.jsonl" ]] || stop_loop "${PH}: no plan file ${E}/${PH}-jobs.jsonl"
  pids=()
  for i in $(seq 0 $((N - 1))); do
    docker run "${SIM_RUN[@]}" "${EV[@]}" -e VLAR_SPARK_PLATFORM="${P0D}/logs/platform.json" "vlar-sim:${C}" \
      python /spark/evaluate.py run --jobs "${E}/${PH}-jobs.jsonl" --shard "${i}/${N}" --out "${OUT}" --pi05-port 8779 \
      "${LIM[@]}" > "${OUT}/shard-${i}.log" 2>&1 &
    pids+=($!)
  done
  rc=0; for p in "${pids[@]}"; do wait "${p}" || rc=1; done
  t1="$(now)"
  python3 "${R}/ops/spark/evalloop.py" split-gate --log "${LD}/gate.jsonl" --start "${t0}" --end "${t1}" --out "${OUT}/gate.jsonl"
  cp "${LD}/gate-check.json" "${OUT}/gate-check.json"
  (( rc == 0 )) || stop_loop "${PH}: a shard failed (${OUT}/shard-*.log)"
  why="$(healthy)" || stop_loop "${PH}: after the job: ${why}"
  want="$(wc -l < "${E}/${PH}-jobs.jsonl")"
  if [[ -n "${EVAL_LIMIT:-}" ]]; then want="$(python3 -c 'import sys; n,s,l=map(int,sys.argv[1:]); print(sum(min(l, len(range(i, n, s))) for i in range(s)))' "${want}" "${N}" "${EVAL_LIMIT}")"; fi
  got="$(cat "${OUT}"/*-results-*.jsonl 2>/dev/null | wc -l)"
  (( got == want )) || stop_loop "${PH}: ${got} of ${want} episodes"
  echo "${PH}" >> "${LD}/done.list"
  echo "   ${PH}: ${got} episodes, $(wc -l < "${OUT}/gate.jsonl") gated requests"
done 3< "${LD}/jobs.tsv"
stop_all
echo "evaluation loop ${LN}: $(wc -l < "${LD}/done.list") of $(wc -l < "${LD}/jobs.tsv") jobs done"
