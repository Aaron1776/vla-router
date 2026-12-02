"""Test isolation for vlar_train's decider registries.

`vlar_train.variants.install()` registers the history features and the two history variants in three module-level
dicts (`history.FEATURES`, `deciders.COLUMNS`, `deciders.PROFILE_OF`) for the rest of the process. The Spark's live
loader calls it (`ops/spark/live.py`, `ensure_decider`), so once tests/test_spark_live.py has run, the tests in
tests/test_train.py that expect nothing registered would see the variants. This fixture snapshots the three dicts
before every test and restores them after it, as test_train.py's own `toy_history` fixture does for its toy
features. Library behaviour is unchanged; every test that needs the variants installs them itself.
"""
import pytest


@pytest.fixture(autouse=True)
def _restore_decider_registries():
    try:
        from vlar_train import deciders, history
    except ImportError:
        yield
        return
    saved = [(d, dict(d)) for d in (history.FEATURES, deciders.COLUMNS, deciders.PROFILE_OF)]
    yield
    for d, was in saved:
        d.clear()
        d.update(was)
