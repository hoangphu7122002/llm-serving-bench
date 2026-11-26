"""Analysis steps are found by file name (s<N>_<name>_io.py), so parallel PRs never edit the same CLI file."""

import importlib

from cli.analysis import steps


def test_steps_are_discovered_in_order_and_expose_run():
    found = steps()
    assert list(found)[0] == "lengths"
    for module in found.values():
        assert callable(importlib.import_module(module).run)
