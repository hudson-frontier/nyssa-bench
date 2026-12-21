from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from nyssa_bench.plugin_discovery import discover_plugins, load_plugins
from nyssa_bench.plugins import PluginRegistry


def entry(name, key):
    ep = Mock()
    ep.name = name
    ep.load.return_value = lambda: SimpleNamespace(
        name=name, register=lambda r: r.policies.update({key: dict})
    )
    return ep


def install(monkeypatch, *entries):
    monkeypatch.setattr(
        "nyssa_bench.plugin_discovery.metadata.entry_points",
        lambda *, group: entries if group == "nyssa_bench.plugins" else (),
    )


def test_discover(monkeypatch):
    a, b = entry("a", "first"), entry("b", "second")
    install(monkeypatch, b, a)
    assert discover_plugins() == ("a", "b")
    a.load.assert_not_called()
    reg = load_plugins(["a"], registry=PluginRegistry())
    assert reg.policies == {"first": dict}
    b.load.assert_not_called()
    with pytest.raises(ValueError):
        load_plugins(["a"], registry=reg)


@pytest.mark.parametrize("key", ["random", "first", "existing", " "])
def test_collision(monkeypatch, key):
    install(monkeypatch, entry("a", "first"), entry("b", key))
    r = PluginRegistry(policies={"existing": dict})
    with pytest.raises(ValueError):
        load_plugins(["a", "b"], registry=r)
    assert r.policies == {"existing": dict}


def test_selection(monkeypatch):
    a = entry("a", "first")
    install(monkeypatch, a)
    for names in [["a", "a"], ["a", "missing"], [""]]:
        with pytest.raises(ValueError):
            load_plugins(names)
    install(monkeypatch, a, a)
    with pytest.raises(ValueError):
        discover_plugins()
    a.load.assert_not_called()


def test_load_failure(monkeypatch):
    b = entry("b", "second")
    b.load.side_effect = ImportError
    install(monkeypatch, entry("a", "first"), b)
    r = PluginRegistry()
    with pytest.raises(ImportError):
        load_plugins(["a", "b"], registry=r)
    assert not r.policies
