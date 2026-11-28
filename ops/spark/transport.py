"""Transport safeguards for the Spark's evaluation runs (`evaluate.py run`); ops-side, no harness change.

Live round 1 lost the X-VLA connection twice ("Remote end closed connection without response", "Connection reset
by peer"). The model servers run uvicorn with its defaults, so a connection idle for 5 s (timeout_keep_alive) is
closed by the server; the harness client (`XVLAClient`, one `requests.Session` per process, no retries) reuses its
pooled connection, and a request sent as the server closes it fails. Two safeguards:

- `no_keepalive(session)`: every request carries `Connection: close`, so each one opens its own localhost connection
  and none is ever reused. Applied to the X-VLA client only: results do not depend on the transport (the X-VLA
  server's results are bit-identical whatever shares a batch, xvla_server.py), and the π0.5 client stays as it is
  (its requests pass the gate, whose log the evaluation loop compares).
- `retry_episode(attempt, health, cleanup)`: an episode that fails with a transport error (`requests` ConnectionError,
  never a server's error answer, `ServerError`) is redone from scratch, after the servers answer `/info` again, up to
  `MAX_TRANSPORT_RETRIES` times. The caller records the retries (`transport_retries` in the result line, outside
  `evalloop.compare`'s compared fields). A redo is the same episode: seeds, fresh simulator and setup count are the
  job's, and the clock is simulated, not wall time.
"""
from __future__ import annotations

import time
from typing import Callable, TypeVar

MAX_TRANSPORT_RETRIES = 2
HEALTH_TRIES, HEALTH_WAIT_S = 6, 10.0

T = TypeVar("T")


def no_keepalive(session) -> None:
    session.headers["Connection"] = "close"


def transport_errors():
    import requests
    return (requests.exceptions.ConnectionError,)


def wait_healthy(health: Callable[[], object], tries: int = HEALTH_TRIES, wait_s: float = HEALTH_WAIT_S,
                 sleep: Callable[[float], None] = time.sleep) -> None:
    """Call `health` (the servers' /info check) until it succeeds; re-raise its last transport error."""
    for k in range(tries):
        try:
            health()
            return
        except transport_errors():
            if k == tries - 1:
                raise
            sleep(wait_s)


def retry_episode(attempt: Callable[[], T], *, health: Callable[[], object], cleanup: Callable[[], None],
                  max_retries: int = MAX_TRANSPORT_RETRIES, log: Callable[[str], None] = print,
                  sleep: Callable[[float], None] = time.sleep) -> tuple[T, list[str]]:
    """(attempt's result, the transport errors that were retried). Any other error is raised at once."""
    errors: list[str] = []
    while True:
        try:
            return attempt(), errors
        except transport_errors() as e:
            if len(errors) >= max_retries:
                raise
            errors.append(type(e).__name__)
            log(f"transport error ({type(e).__name__}), retry {len(errors)} of {max_retries}: health check, "
                f"then the episode again from scratch")
            cleanup()
            wait_healthy(health, sleep=sleep)
