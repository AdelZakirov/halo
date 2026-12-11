"""How a memory run ends early and what it keeps on the way: a file `stop` in the output directory ends it at the next
step a multiple of the check period, and only then; each score before the last saves the weights over the previous
save in <output_dir>-last, with the history so far."""

import json
from pathlib import Path
from types import SimpleNamespace

from transformers import TrainerControl

from memory.train import EpisodeEvaluation, StopOnFile


def _stops(tmp_path, step: int) -> bool:
    control = TrainerControl()
    callback = StopOnFile(SimpleNamespace(replicas=None), every=50)
    callback.on_step_end(SimpleNamespace(output_dir=str(tmp_path)), SimpleNamespace(global_step=step), control)
    return control.should_training_stop


def test_the_run_stops_at_a_checked_step_once_the_file_stands(tmp_path):
    assert not _stops(tmp_path, 50)
    (tmp_path / "stop").touch()
    assert not _stops(tmp_path, 49)
    assert _stops(tmp_path, 50)


def test_a_score_saves_the_weights_over_the_last_save(tmp_path):
    saved = []
    trainer = SimpleNamespace(
        replicas=None, save_model=lambda out: (saved.append(out), Path(out).mkdir(exist_ok=True))
    )
    evaluation = EpisodeEvaluation(trainer, tokenizer=None)
    for step in (100, 200):
        evaluation.history.append({"step": step})
        evaluation._save_last(str(tmp_path / "output"), step)
    assert saved == [str(tmp_path / "output-last")] * 2
    result = json.loads((tmp_path / "output-last" / "result.json").read_text())
    assert result == {"step": 200, "history": [{"step": 100}, {"step": 200}]}
