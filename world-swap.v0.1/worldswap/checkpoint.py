"""Reading weights: our own checkpoints, and the published YOLOv8-seg ones without the package they came from."""

from __future__ import annotations

import pickle
from collections import OrderedDict
from pathlib import Path

import torch

from .classes import published_rows
from .model import Segmenter, load_published


class _Husk:
    """Stands in for a class of a package we do not have: keeps the attributes, runs none of its code."""

    def __init__(self, *_, **__):
        pass

    def __setstate__(self, state) -> None:
        self.__dict__.update(state if isinstance(state, dict) else {})


class _HuskPickle:
    """A `pickle_module` for torch.load that builds tensors and containers, and husks for everything else. A
    checkpoint is a program that pickle runs; this one can only store data."""

    class Unpickler(pickle.Unpickler):
        SAFE = {("collections", "OrderedDict"), ("torch._utils", "_rebuild_tensor_v2"), ("torch._utils", "_rebuild_parameter"),
                ("torch", "Size"), ("builtins", "set")}

        def find_class(self, module: str, name: str):
            if (module, name) in self.SAFE or (module == "torch" and name.endswith("Storage")):
                return super().find_class(module, name)
            return type(name, (_Husk,), {})

    load, dump, Pickler, loads, dumps = pickle.load, pickle.dump, pickle.Pickler, pickle.loads, pickle.dumps
    __name__ = "husk_pickle"


def _tensors(husk: _Husk, prefix: str = "") -> "OrderedDict[str, torch.Tensor]":
    """The state dict of a module that was unpickled as a husk, in the usual order: own tensors, then children."""
    out: OrderedDict[str, torch.Tensor] = OrderedDict()
    for group in ("_parameters", "_buffers"):
        out.update({prefix + k: v for k, v in husk.__dict__.get(group, {}).items() if v is not None})
    for name, child in husk.__dict__.get("_modules", {}).items():
        out.update(_tensors(child, f"{prefix}{name}."))
    return out


def read_published(path: Path) -> "OrderedDict[str, torch.Tensor]":
    """float32 state dict of a published `yolov8*-seg.pt`, which stores the whole model object."""
    file = torch.load(path, map_location="cpu", weights_only=False, pickle_module=_HuskPickle)
    return OrderedDict((k, v.float()) for k, v in _tensors(file["ema"] or file["model"]).items())


def load_weights(model: Segmenter, path: str | Path, names: tuple[str, ...]) -> str:
    """Fill `model` from a checkpoint of ours or from a published one. Returns a line saying what was done."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"model.init: {path} does not exist")
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError:                      # holds a model object, not just tensors
        rows = published_rows(names)
        skipped = load_published(model, read_published(path), rows)
        if skipped:
            raise SystemExit(f"model.init: {path} has another size than the config asks for ({len(skipped)} tensors do not "
                             f"fit, the first is {skipped[0]}). The published n size needs model.width=0.25, model.class_width=80")
        return f"{path.name}, a published COCO checkpoint; {len(rows)} of {len(names)} classes known"
    model.load_state_dict(state["weights"])
    return f"{path.name}, step {state['step']} of an earlier run"


def load_segmenter(path: str | Path) -> tuple[Segmenter, tuple[str, ...]]:
    """The averaged weights of one of our checkpoints, with the names of its classes."""
    if not Path(path).exists():
        raise SystemExit(f"No checkpoint at {path}. Train one with scripts/train.py")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = Segmenter(**state["args"])
    model.load_state_dict(state["weights"])
    return model.eval(), tuple(state["names"])


def load_start_scores(path: str | Path) -> dict[str, float]:
    """{class: score from which a detection may start an object of the video}, measured on the validation photos; empty
    for weights that were never scored (`metrics.MaskAP.start_scores`)."""
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError:                      # published weights
        return {}
    return dict(zip(state["names"], state["start_scores"])) if "start_scores" in state else {}
