#!/usr/bin/env bash
# cap-seconds: 86400
# DAgger branch labels on the Spark (ops/spark/dagger.py, branches.py): b1 and b2 with 3 seeds each at the decision
# points stage 2 drew from a DAgger collection (SPEC §7, §9), restored from the collection's own snapshots, π0.5
# through the gate (port 8779, one /act in flight), frozen calibration. Step 660 with the parents taken from the
# collection folder instead of the base reproduction, and the plan made beforehand (`dagger.py plan`).
#   DG_COLLECTION  the collection's output folder (evaluate.py run --out: records/<phase>/<job>/...)
#   DG_LABELS      output folder: plan/ (from dagger.py plan, required), branches/, dataset/, gate.jsonl, obs/
#   DG_SHARDS      parallel simulator processes (default 8);  DG_LIMIT  jobs per shard (a smoke run: no dataset)
#   DG_NOTE        the dataset README's first line
# Resumable: a rerun skips every branch job already in a shard's results file (branches.py run).
source /opt/vla-router/ops/vm/phase0/lib.sh
need_images
D="${DG_LABELS:?output folder}"; BASE="${DG_COLLECTION:?collection folder}"; N="${DG_SHARDS:-8}"
PD="${D}/plan"; mkdir -p "${D}/obs" "${D}/branches"
CALF="${CAL_DIR}/calibration.yaml"
[[ -s "${CALF}" ]] || need_input "no frozen calibration file in ${CAL_DIR}"
[[ -s "${PD}/plan.json" && -s "${PD}/labels.json" ]] || need_input "no plan in ${PD} (run dagger.py plan first)"
[[ -d "${BASE}/records" ]] || need_input "no collection records in ${BASE}"
EV=(-e VLAR_CALIBRATION="${CALF}" -e VLAR_SPARK_PLATFORM="${P0D}/logs/platform.json" -v "${R}/ops/spark:/spark:ro" -v "${D}:${D}")
stop_all() { docker rm -f vlar-pi05-gate >/dev/null 2>&1; systemctl stop vlar-xvla vlar-pi05; }
[[ -s /etc/vlar/batching.env ]] || write_batching_env
source /etc/vlar/batching.env
systemctl start vlar-xvla vlar-pi05 || fail "model servers did not start"
wait_servers || { stop_all; fail "model servers not answering /info after 10 minutes"; }
docker run -d --rm --name vlar-pi05-gate --network host -v "${R}/ops/spark:/spark:ro" -v "${D}:${D}" \
  vlar-aarch64-base python3 /spark/pi05_gate.py --listen 8779 --backend 127.0.0.1:8778 --log "${D}/gate.jsonl" >/dev/null
for _ in $(seq 1 30); do curl -sf http://127.0.0.1:8779/info | grep -q '"max_in_flight": 1' && break; sleep 2; done
curl -sf http://127.0.0.1:8779/info | python3 -c 'import json,sys; g=json.load(sys.stdin)["gate"]; print("gate:", g); sys.exit(0 if g["mode"]=="gate" and g["max_in_flight"]==1 else 1)' \
  || { stop_all; fail "the π0.5 gate is not on"; }
[[ -s "${D}/obs/pi05_requests.json" ]] || docker run "${SIM_RUN[@]}" "${EV[@]}" "vlar-sim:${C}" \
  vlar-ops step2 capture --out "${D}/obs" >/dev/null || { stop_all; fail "request capture failed"; }
docker run "${GPU_RUN[@]}" -v "${D}:${D}" -v "${R}/ops/spark:/spark:ro" "vlar-pi05:${C}" python /spark/gate_check.py \
  --obs "${D}/obs" --max-batch "${VLAR_MAX_BATCH}" --out "${D}/gate-check.json" | tail -n 1 \
  || { stop_all; fail "gate startup check failed (${D}/gate-check.json)"; }
LIM=(); [[ -n "${DG_LIMIT:-}" ]] && LIM=(--limit "${DG_LIMIT}")
pids=(); rc=0
for i in $(seq 0 $((N - 1))); do
  docker run "${SIM_RUN[@]}" "${EV[@]}" "vlar-sim:${C}" python /spark/branches.py run --plan "${PD}/plan.json" \
    --base "${BASE}" --out "${D}/branches" --shard "${i}/${N}" --pi05-port 8779 "${LIM[@]}" > "${D}/branches/shard-${i}.log" 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "${p}" || rc=1; done
stop_all
(( rc == 0 )) || fail "a branch shard failed (${D}/branches/shard-*.log)"
python3 - "${D}" "${PD}/plan.json" <<'PY'
import glob, json, sys
rows = [json.loads(l) for f in glob.glob(f"{sys.argv[1]}/branches/results-*.jsonl") for l in open(f)]
want = sum(1 for l in open(sys.argv[2]) if l.strip()) - 1
by = {}
for x in rows:
    b = by.setdefault(x["run"]["branch"], {"runs": 0, "success": 0, "pi05_requests": 0})
    b["runs"] += 1; b["success"] += bool(x["run"]["success"]); b["pi05_requests"] += int(x["run"]["pi05_requests"] or 0)
print("branches", len(rows), "of", want, "jobs", by, "gates", sorted({json.dumps(x["pi05_gate"], sort_keys=True) for x in rows}))
log = [json.loads(l) for l in open(sys.argv[1] + "/gate.jsonl")]
print("gate log: /act", len(log), "max in flight on arrival", max((r["in_flight_on_arrival"] for r in log), default=0),
      "non-200", sum(r["status"] != 200 for r in log))
PY
if [[ -n "${DG_LIMIT:-}" ]]; then echo "smoke run (DG_LIMIT=${DG_LIMIT}): no dataset assembled"; exit 0; fi
got="$(cat "${D}"/branches/results-*.jsonl | wc -l)"; want="$(( $(grep -c . "${PD}/plan.json") - 1 ))"
(( got == want )) || fail "${got} of ${want} branch jobs finished"
docker run --rm -v "${P0D}:${P0D}" -v "${D}:${D}" -v "${BASE}:${BASE}" -v "${R}/ops/spark:/spark:ro" vlar-aarch64-base python3 /spark/branches.py \
  assemble --base "${BASE}" --runs "${D}/branches" --plan-dir "${PD}" --out "${D}/dataset" \
  --note "${DG_NOTE:-DAgger branch dataset from the Spark}" || fail "dataset assembly failed"
