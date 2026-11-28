"""ops/spark/transport.py on CPU, against local stub servers: the keep-alive failure, its removal by
`no_keepalive`, the episode retry on an injected connection error, and the evaluation loop's comparison ignoring
the retry count. Needs `requests`; the uvicorn tests also need uvicorn and fastapi (skipped without them).

The race itself (uvicorn's 5 s keep-alive timeout against a client pausing about 5 s) is statistical; it runs only
with VLAR_SLOW_TRANSPORT=<posts> set (each post waits about 5 s)."""
import importlib.util
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path

import pytest

requests = pytest.importorskip("requests")
HERE = Path(__file__).parents[1] / "ops" / "spark"
sys.path.insert(0, str(HERE))
import transport  # noqa: E402

SPEC = importlib.util.spec_from_file_location("evalloop", HERE / "evalloop.py")
L = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(L)


class StaleStub:
    """An HTTP server that answers the first request on each connection and keeps the connection open (keep-alive),
    unless the request says `Connection: close`; a second request on the same connection finds it closed without
    an answer, as when uvicorn's keep-alive timeout closes a pooled connection while the client reuses it."""

    def __init__(self):
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(16)
        self.port = self.sock.getsockname()[1]
        self.connections = 0
        self.answered = 0
        threading.Thread(target=self._serve, daemon=True).start()

    def _read_request(self, conn):
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = conn.recv(65536)
            if not chunk:
                return None
            buf += chunk
        head, _, body = buf.partition(b"\r\n\r\n")
        lines = head.decode("latin-1").split("\r\n")
        hdr = {k.strip().lower(): v.strip() for k, _, v in (h.partition(":") for h in lines[1:])}
        n = int(hdr.get("content-length", 0))
        while len(body) < n:
            body += conn.recv(65536)
        return hdr

    def _serve(self):
        while True:
            conn, _ = self.sock.accept()
            self.connections += 1
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn):
        with conn:
            hdr = self._read_request(conn)
            if hdr is None:
                return
            close = hdr.get("connection", "").lower() == "close"
            body = b'{"ok": true}'
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n%s\r\n%s"
                         % (len(body), b"Connection: close\r\n" if close else b"", body))
            self.answered += 1
            if close:
                return
            self._read_request(conn)          # the reused connection: read the request, close without answering

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}/act"


def test_a_reused_keepalive_connection_fails_like_round_1():
    stub = StaleStub()
    s = requests.Session()
    assert s.post(stub.url, json={"k": 0}, timeout=5).json() == {"ok": True}
    with pytest.raises(requests.exceptions.ConnectionError, match="Remote end closed connection without response"):
        s.post(stub.url, json={"k": 1}, timeout=5)
    assert stub.connections == 1


def test_no_keepalive_opens_a_connection_per_request_and_never_fails():
    stub = StaleStub()
    s = requests.Session()
    transport.no_keepalive(s)
    for k in range(20):
        assert s.post(stub.url, json={"k": k}, timeout=5).json() == {"ok": True}
    assert stub.connections == 20 and stub.answered == 20


def test_the_retry_recovers_from_an_injected_connection_error():
    stub = StaleStub()
    s = requests.Session()                    # keep-alive on: the second post fails, as in round 1
    s.post(stub.url, json={"warm": True}, timeout=5)
    calls, health, cleanup, logs = [], [], [], []

    def episode():
        calls.append(len(calls))
        return s.post(stub.url, json={"episode": len(calls)}, timeout=5).json()

    def check():
        health.append(1)
        requests.post(stub.url, json={"info": True}, timeout=5, headers={"Connection": "close"})

    got, errs = transport.retry_episode(episode, health=check, cleanup=lambda: cleanup.append(1), log=logs.append,
                                        sleep=lambda _: None)
    assert got == {"ok": True} and errs == ["ConnectionError"] and len(calls) == 2
    assert health == [1] and cleanup == [1] and "retry 1 of 2" in logs[0]


def test_the_retry_gives_up_after_two_and_never_retries_a_server_error():
    def boom():
        raise requests.exceptions.ConnectionError("reset by peer")
    n = []
    with pytest.raises(requests.exceptions.ConnectionError):
        transport.retry_episode(lambda: (n.append(1), boom()), health=lambda: None, cleanup=lambda: None,
                                log=lambda m: None, sleep=lambda _: None)
    assert len(n) == 3                        # the first try and two retries
    try:
        from vlar_harness.servers.clients import ServerError
    except ImportError:
        class ServerError(RuntimeError):
            pass
    m = []
    with pytest.raises(ServerError):
        transport.retry_episode(lambda: (m.append(1), (_ for _ in ()).throw(ServerError("X-VLA /act failed (500)"))),
                                health=lambda: None, cleanup=lambda: None, log=lambda _: None, sleep=lambda _: None)
    assert len(m) == 1
    with pytest.raises(requests.exceptions.ReadTimeout):   # a timeout is not a connection error: not retried
        transport.retry_episode(lambda: (_ for _ in ()).throw(requests.exceptions.ReadTimeout("slow")),
                                health=lambda: None, cleanup=lambda: None, log=lambda _: None, sleep=lambda _: None)


def test_the_health_check_waits_for_the_servers_to_answer_again():
    tries, waits = [], []

    def health():
        tries.append(1)
        if len(tries) < 3:
            raise requests.exceptions.ConnectionError("refused")
    transport.wait_healthy(health, tries=5, wait_s=10.0, sleep=waits.append)
    assert len(tries) == 3 and waits == [10.0, 10.0]
    with pytest.raises(requests.exceptions.ConnectionError):
        transport.wait_healthy(lambda: (_ for _ in ()).throw(requests.exceptions.ConnectionError("x")), tries=2,
                               wait_s=0, sleep=lambda _: None)


def test_compare_ignores_the_retry_count(tmp_path):
    assert "transport_retries" not in L.SAME and "transport_errors" not in L.SAME
    base = {"job_id": "j1", "run_id": "eval_random_x/t0/i0", "setup_count": 2,
            "run": {"run_id": "eval_random_x/t0/i0", "success": True, "steps": 300}, "policy": {"method": "random"},
            "decisions": [], "calibration_hash": "b8", "image_digests": {}, "servers": {}, "pi05_gate": {}}
    for d, extra in (("a", {"transport_retries": 0, "transport_errors": []}),
                     ("b", {"transport_retries": 2, "transport_errors": ["ConnectionError"] * 2})):
        (tmp_path / d).mkdir()
        (tmp_path / d / "eval_random_x-results-0.jsonl").write_text(json.dumps({**base, **extra}) + "\n")
    rep = L.compare(tmp_path / "a", tmp_path / "b")
    assert rep["equal"] and rep["transport_retries"] == [0, 2]


def test_compare_can_leave_out_newly_logged_decision_fields(tmp_path):
    old = {"index": 3, "step": 30, "choice": "escalate", "p_continue": 0.4}
    new = {**old, "can_escalate": True, "budget_remaining": 200}
    for d, dec in (("old", old), ("new", new), ("other", {**new, "choice": "local"})):
        (tmp_path / d).mkdir()
        (tmp_path / d / "x-results-0.jsonl").write_text(json.dumps(
            {"job_id": "j", "run_id": "eval_decider_x/t0/i0", "run": {"run_id": "eval_decider_x/t0/i0"},
             "decisions": [dec]}) + "\n")
    assert not L.compare(tmp_path / "old", tmp_path / "new")["equal"]
    ign = ["can_escalate", "budget_remaining", "abandoned"]
    assert L.compare(tmp_path / "old", tmp_path / "new", ign)["equal"]
    assert not L.compare(tmp_path / "old", tmp_path / "other", ign)["equal"]


# ------------------------------------------------------------------ uvicorn, as the model servers run it

def uvicorn_stub(port_holder, keep_alive=None):
    uvicorn = pytest.importorskip("uvicorn")
    fastapi = pytest.importorskip("fastapi")
    app = fastapi.FastAPI()
    peers = []

    @app.post("/act")
    def act(request: fastapi.Request, body: dict):
        peers.append(request.client.port)
        return {"ok": True}
    sock = socket.socket(); sock.bind(("127.0.0.1", 0)); port = sock.getsockname()[1]; sock.close()
    kw = {} if keep_alive is None else {"timeout_keep_alive": keep_alive}
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", **kw))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    port_holder.append(port)
    return server, peers


def test_uvicorn_reuses_one_connection_unless_no_keepalive():
    holder = []
    server, peers = uvicorn_stub(holder)
    url = f"http://127.0.0.1:{holder[0]}/act"
    s = requests.Session()
    for k in range(5):
        s.post(url, json={"k": k}, timeout=5)
    assert len(set(peers)) == 1
    peers.clear()
    t = requests.Session(); transport.no_keepalive(t)
    for k in range(5):
        t.post(url, json={"k": k}, timeout=5)
    assert len(set(peers)) == 5
    server.should_exit = True


@pytest.mark.skipif(not os.environ.get("VLAR_SLOW_TRANSPORT"), reason="statistical; set VLAR_SLOW_TRANSPORT=<posts>")
def test_uvicorn_default_keepalive_race_at_5s_gaps_and_none_without_keepalive():
    import random
    n = int(os.environ["VLAR_SLOW_TRANSPORT"])
    holder = []
    server, _ = uvicorn_stub(holder)              # uvicorn's defaults, as the model servers run (5 s keep-alive)
    url = f"http://127.0.0.1:{holder[0]}/act"
    counts = {}
    for name, close in (("keepalive", False), ("no_keepalive", True)):
        s, rnd, fails = requests.Session(), random.Random(0), 0
        if close:
            transport.no_keepalive(s)
        s.post(url, json={}, timeout=10)
        for k in range(n):
            time.sleep(5.0 + rnd.uniform(-0.03, 0.03))
            try:
                s.post(url, json={"k": k}, timeout=10)
            except requests.exceptions.ConnectionError:
                fails += 1
        counts[name] = fails
    print("transport race:", n, "posts per client at about 5 s gaps, failures:", counts)
    server.should_exit = True
    assert counts["no_keepalive"] == 0
    assert counts["keepalive"] > 0, "no failure this time: the race is statistical (raise the post count)"
