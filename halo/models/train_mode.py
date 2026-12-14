"""A module tree's ``train(mode)`` that skips its walk while the tree still holds the modules and modes its last walk
left. HF's Trainer calls ``model.train()`` every step, and on a tree of thousands of modules that walk holds the host
for milliseconds while the GPU waits for the step's first kernel."""

from __future__ import annotations

import logging

from torch import nn
from torch.nn.modules.module import register_module_module_registration_hook
from transformers import PreTrainedModel

logger = logging.getLogger(__name__)


def _snapshot(root: nn.Module) -> list[tuple[nn.Module, int]] | None:
    """Every module ``root.train`` reaches, each with its child-slot count; ``None`` when one switches its mode through
    a ``train`` that may do more than set the flag at an unchanged mode, whose call cannot be skipped."""
    tree, seen, pending = [], set(), [root]
    while pending:
        module = pending.pop()
        if id(module) in seen:
            continue
        seen.add(id(module))
        # The root's own attribute is the cache; what it wraps is its class's.
        train = type(root).train if module is root else getattr(module.train, "__func__", None)
        if train not in (nn.Module.train, PreTrainedModel.train):
            logger.info(
                f"HALO_TRAIN_MODE_CACHE is off: {type(module).__qualname__}.train runs on every call, so the walk "
                "that reaches it stays."
            )
            return None
        tree.append((module, len(module._modules)))
        pending.extend(child for child in module._modules.values() if child is not None)
    return tree


class _TrainModeCache:
    """``root.train`` returns at once when the mode matches the last walk's, no module has been registered anywhere
    since, and every module the walk reached keeps that mode and its child-slot count; any other call walks the tree.
    A submodule put in place by writing ``_modules`` without changing its slot count is not seen."""

    def __init__(self, root: nn.Module) -> None:
        self.root = root
        self.walk = root.train
        self.tree: list[tuple[nn.Module, int]] | None = None
        self.mode: bool | None = None
        self.registration_hook = register_module_module_registration_hook(self.forget)

    def forget(self, *_) -> None:
        self.tree = None

    def train(self, mode: bool = True) -> nn.Module:
        tree = self.tree
        if (
            tree is not None
            and mode is self.mode
            and all(module.training is mode and len(module._modules) == slots for module, slots in tree)
        ):
            return self.root
        result = self.walk(mode)
        self.tree, self.mode = _snapshot(self.root), mode
        if self.tree is None:
            self.registration_hook.remove()
            del self.root.__dict__["train"]
        return result


def install_train_mode_cache(root: nn.Module) -> None:
    """Wrap ``root.train`` in a cache that skips the module walk while nothing it would change has changed; a tree
    holding a module whose own ``train`` must run keeps the stock walk. Idempotent."""
    if "train" not in root.__dict__:
        root.train = _TrainModeCache(root).train
