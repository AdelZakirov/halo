#!/usr/bin/env python
"""``install_train_mode_cache`` skips ``root.train``'s module walk only while the walk would change nothing: a flag
flipped below the root, a module registered or inserted, a mode change, or a module whose own ``train`` must run all
bring the walk back, and the tree ends where the stock walk leaves it."""

from __future__ import annotations

import pytest
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM

from halo.models.train_mode import install_train_mode_cache


def _tree(kind: str) -> nn.Module:
    if kind == "pretrained":
        config = LlamaConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2
        )
        return LlamaForCausalLM(config)
    return nn.Sequential(nn.Linear(4, 4), nn.ModuleList([nn.Dropout(), nn.Linear(4, 4)]))


@pytest.fixture
def walks(monkeypatch):
    """How many modules the stock walk has visited: ``nn.Module.train`` lists each one's children."""
    count = []
    children = nn.Module.children

    def counting_children(self):
        count.append(self)
        return children(self)

    monkeypatch.setattr(nn.Module, "children", counting_children)
    return count


@pytest.mark.parametrize("kind", ["sequential", "pretrained"])
def test_an_unchanged_tree_skips_the_walk(walks, kind):
    root = _tree(kind)
    install_train_mode_cache(root)
    install_train_mode_cache(root)
    assert root.train() is root
    assert walks, "the first call skipped the walk it needs for its snapshot"
    walks.clear()
    assert root.train() is root
    assert not walks, "an unchanged tree was walked"
    assert all(module.training for module in root.modules())


@pytest.mark.parametrize("change", ["flag", "registered", "inserted", "mode"])
def test_a_change_the_walk_would_undo_brings_the_walk_back(walks, change):
    root = _tree("sequential")
    install_train_mode_cache(root)
    root.train()
    if change == "flag":
        root[1][0].eval()
    if change == "registered":
        root[1][1].extra = nn.Linear(4, 4).eval()
    if change == "inserted":
        # ModuleList.insert writes _modules straight, which fires no registration hook.
        root[1].insert(0, nn.Linear(4, 4).eval())
    if change == "mode":
        root.eval()
        assert not any(module.training for module in root.modules())
    walks.clear()
    root.train()
    assert walks, f"a {change} change skipped the walk"
    assert all(module.training for module in root.modules())


def test_a_module_whose_own_train_must_run_keeps_the_stock_walk(walks):
    calls = []

    class OwnTrain(nn.Linear):
        def train(self, mode=True):
            calls.append(mode)
            return super().train(mode)

    root = nn.Sequential(nn.Linear(4, 4), OwnTrain(4, 4))
    install_train_mode_cache(root)
    root.train()
    root.train()
    assert calls == [True, True], "the override was skipped"
    assert "train" not in root.__dict__, "the cache stayed installed over a train override"


def test_a_mode_that_is_not_a_bool_raises_as_the_stock_walk_does():
    root = _tree("sequential")
    install_train_mode_cache(root)
    root.train()
    with pytest.raises(ValueError, match="boolean"):
        root.train(1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
