import runpy
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINTS = [
    ("task_cls.py", "wsreg.tasks.task_cls"),
    ("task_seg.py", "wsreg.tasks.task_seg"),
    ("gb_mnist.py", "wsreg.tasks.gb_mnist"),
    ("gb_omni.py", "wsreg.tasks.gb_omni"),
    ("prep_data.py", "wsreg.data.omniglot_prep"),
    ("prep_data_s.py", "wsreg.data.omniglot_prep_s"),
    ("zoo.py", "wsreg.tasks.omniglot.zoo"),
    ("train_f.py", "wsreg.tasks.omniglot.train_f"),
    ("eval_f.py", "wsreg.tasks.omniglot.eval_f"),
    ("fewshot.py", "wsreg.tasks.omniglot.fewshot"),
    ("pretrain.py", "wsreg.tasks.omniglot.pretrain"),
    ("diag.py", "wsreg.tasks.omniglot.diag"),
    ("joint.py", "wsreg.tasks.omniglot.joint"),
    ("joint3.py", "wsreg.tasks.omniglot.joint3"),
    ("joint4.py", "wsreg.tasks.omniglot.joint4"),
    ("joint5.py", "wsreg.tasks.omniglot.joint5"),
    ("joint6.py", "wsreg.tasks.omniglot.joint6"),
    ("joint7.py", "wsreg.tasks.omniglot.joint7"),
    ("fewshot3.py", "wsreg.tasks.omniglot.fewshot3"),
    ("pretrain_aug.py", "wsreg.tasks.omniglot.pretrain_aug"),
    ("pretrain_full.py", "wsreg.tasks.omniglot.pretrain_full"),
    ("pretrain2.py", "wsreg.tasks.omniglot.pretrain2"),
    ("ft_cnn.py", "wsreg.tasks.omniglot.ft_cnn"),
    ("protonet.py", "wsreg.tasks.omniglot.protonet"),
    ("fewshot_feat.py", "wsreg.tasks.omniglot.fewshot_feat"),
    ("old_symbols.py", "wsreg.tasks.omniglot.old_symbols"),
    ("old_symbols2.py", "wsreg.tasks.omniglot.old_symbols2"),
    ("fs_diag.py", "wsreg.tasks.omniglot.fs_diag"),
    ("curves.py", "wsreg.tasks.omniglot.curves"),
    ("curves3.py", "wsreg.tasks.omniglot.curves3"),
    ("curves4.py", "wsreg.tasks.omniglot.curves4"),
    ("fewshot_table.py", "wsreg.tasks.omniglot.fewshot_table"),
    ("jacdiag.py", "wsreg.tasks.omniglot.jacdiag"),
    ("jacdir.py", "visualization.jacdir"),
    ("thr_rules.py", "visualization.thr_rules"),
]


@pytest.mark.parametrize(("script", "module"), ENTRYPOINTS)
def test_legacy_cli_entrypoint_dispatches_to_package(monkeypatch, script, module):
    calls = []

    def record_call(module_name, run_name=None):
        calls.append((module_name, run_name))

    monkeypatch.setattr(runpy, "run_module", record_call)
    monkeypatch.setattr(sys, "argv", [script])

    runpy.run_path(str(ROOT / script), run_name="__main__")

    assert calls == [(module, "__main__")]
