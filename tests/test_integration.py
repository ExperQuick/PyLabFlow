import builtins
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest

import plf.experiment as exp
from plf._transfer_utils import TransferContext
from plf.context import get_caller, get_shared_data
from plf.danger import corrupt_ppl
from plf.experiment import (
    PipeLine,
    archive_ppl,
    delete_ppl,
    get_matching_ppls,
    get_ppl_status,
    get_ppls,
    get_runnings,
    multi_run,
    transfer_ppl,
)
from plf.lab import create_clone, create_project, init_clone, lab_setup
from plf.utils import Component, Db


SAMPLE_WORKFLOW_CODE = '''
import os
from typing import Any, Dict, Optional
from plf.utils import Component, WorkFlow


class SampleComponent(Component):
    def _setup(self, args: Dict[str, Any]):
        self.val = args.get("val", 0)


class SampleWorkflow(WorkFlow):
    def _setup(self, args: Dict[str, Any]):
        self.template = {"comp_a"}
        self.paths = ["results"]

    def new(self, args: Dict[str, Any]):
        if not self.template.issubset(set(args.keys())):
            raise ValueError("Missing required args")

    def prepare(self):
        self.comp_a = self.load_component(**self.P.cnfg["args"]["comp_a"])
        return True

    def run(self):
        out_path = self.P.get_path("results")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(f"val={self.comp_a.val}")

    def get_path(self, of: str, pplid: str, args: Optional[Dict] = None) -> str:
        if of == "results":
            return os.path.join("Results", f"{pplid}_result.txt")
        raise NotImplementedError(of)

    def clean(self):
        out_path = self.P.get_path("results")
        if os.path.exists(out_path):
            os.remove(out_path)

    def status(self):
        out_path = self.P.get_path("results")
        return {"has_result": os.path.exists(out_path)}
'''


@pytest.fixture
def lab_project(tmp_path):
    comp_dir = tmp_path / "components"
    comp_dir.mkdir(parents=True, exist_ok=True)
    wf_file = comp_dir / "sample_wf.py"
    wf_file.write_text(SAMPLE_WORKFLOW_CODE, encoding="utf-8")

    settings = {
        "project_name": "IntegLab",
        "project_dir": str(tmp_path),
        "component_dir": str(comp_dir),
    }
    settings_path = create_project(settings)
    lab_setup(settings_path)
    return {
        "tmp_path": tmp_path,
        "settings_path": settings_path,
        "data_path": Path(get_shared_data()["data_path"]),
        "comp_dir": comp_dir,
    }


def _make_cfg(val=1):
    return {
        "workflow": {"loc": "sample_wf.SampleWorkflow", "args": {}},
        "args": {
            "comp_a": {"loc": "sample_wf.SampleComponent", "args": {"val": val}},
        },
    }


def test_end_to_end_pipeline_lifecycle(lab_project):
    data_path = lab_project["data_path"]

    # 1. Create and run a pipeline
    p1 = PipeLine()
    p1.new(pplid="ppl_e2e_1", args=_make_cfg(val=7))
    p1.prepare()
    p1.run()

    assert "ppl_e2e_1" in get_ppls()
    status_df = get_ppl_status(["ppl_e2e_1"])
    assert bool(status_df.loc["ppl_e2e_1", "has_result"]) is True

    result_file = data_path / "Results" / "ppl_e2e_1_result.txt"
    assert result_file.read_text(encoding="utf-8") == "val=7"

    # 2. Archive and verify active -> Archived move
    archive_ppl(["ppl_e2e_1"])
    assert "ppl_e2e_1" not in get_ppls()
    assert not result_file.exists()
    assert (data_path / "Archived" / "Results" / "ppl_e2e_1_result.txt").exists()
    assert (data_path / "Archived" / "Configs" / "ppl_e2e_1.json").exists()

    # 3. Unarchive should NOT mutate shared data_path
    before_data_path = get_shared_data()["data_path"]
    archive_ppl(["ppl_e2e_1"], reverse=True)
    assert get_shared_data()["data_path"] == before_data_path
    assert "ppl_e2e_1" in get_ppls()
    assert result_file.exists()

    # 4. Re-archive and delete permanently
    archive_ppl(["ppl_e2e_1"])
    delete_ppl(["ppl_e2e_1"])
    assert not (data_path / "Archived" / "Configs" / "ppl_e2e_1.json").exists()
    assert not (data_path / "Archived" / "Results" / "ppl_e2e_1_result.txt").exists()

    with Db(str(data_path / "Archived" / "ppls.db")) as db:
        rows = db.query("SELECT pplid FROM ppls WHERE pplid = ?", ("ppl_e2e_1",))
    assert rows == []


def test_experiment_exports_and_multi_run(lab_project):
    for name in ("multi_run", "get_runnings", "get_matching_ppls"):
        assert name in exp.__all__

    p1 = PipeLine()
    p1.new(pplid="ppl_m1", args=_make_cfg(val=11))
    p2 = PipeLine()
    p2.new(pplid="ppl_m2", args=_make_cfg(val=22))

    # Partial subset of existing pipelines should succeed
    multi_run(["ppl_m1"])
    assert (lab_project["data_path"] / "Results" / "ppl_m1_result.txt").exists()
    assert not (lab_project["data_path"] / "Results" / "ppl_m2_result.txt").exists()

    # Unknown pipeline should raise ValueError
    with pytest.raises(ValueError, match="ppl_missing"):
        multi_run(["ppl_missing"])

    assert isinstance(get_matching_ppls("ppl_m1"), dict)


def test_archive_blocks_running_pipeline_and_stop_scopes_by_pplid(lab_project):
    p1 = PipeLine()
    p1.new(pplid="ppl_r1", args=_make_cfg(val=1))
    p2 = PipeLine()
    p2.new(pplid="ppl_r2", args=_make_cfg(val=2))

    logid = get_shared_data()["logid"]
    with Db(str(lab_project["data_path"] / "ppls.db")) as db:
        db.execute("INSERT INTO runnings (pplid, logid) VALUES (?, ?)", ("ppl_r1", logid))
        db.execute("INSERT INTO runnings (pplid, logid) VALUES (?, ?)", ("ppl_r2", logid))

    # archive_ppl must detect ppl_r1 in df['pplid'].values and skip archiving
    archive_ppl(["ppl_r1"])
    assert "ppl_r1" in get_ppls()

    # stop_running on ppl_r1 must only stop ppl_r1, leaving ppl_r2 running
    p1.load("ppl_r1")
    p2.load("ppl_r2")
    p1.stop_running()
    assert p1.should_running is False
    assert p2.should_running is True

    runnings = get_runnings().set_index("pplid")
    assert runnings.loc["ppl_r1", "parity"] == "stop"
    assert pd.isna(runnings.loc["ppl_r2", "parity"])


def test_transfer_ppl_sqlite_export_and_import(lab_project):
    p = PipeLine()
    p.new(pplid="ppl_tx", args=_make_cfg(val=99))
    p.prepare()
    p.run()

    transfer_ppl(["ppl_tx"], transfer_type="export", mode="move")
    assert "ppl_tx" not in get_ppls()
    assert (lab_project["data_path"] / "Transfer" / "Configs" / "ppl_tx.json").exists()

    transfer_ppl(["ppl_tx"], transfer_type="import", mode="copy")
    assert "ppl_tx" in get_ppls()
    assert (lab_project["data_path"] / "Configs" / "ppl_tx.json").exists()


def test_lab_setup_backfill_and_clone_and_transfer_context(tmp_path):
    # Legacy settings missing lab_role should be backfilled using setting_path
    settings = {
        "project_name": "LegacyLab",
        "project_dir": str(tmp_path),
        "component_dir": str(tmp_path / "comps"),
    }
    settings_path = create_project(settings)
    with open(settings_path, encoding="utf-8") as f:
        saved = json.load(f)
    del saved["lab_role"]
    with open(settings_path, "w", encoding="utf-8") as f:
        json.dump(saved, f)

    lab_setup(settings_path)
    with open(settings_path, encoding="utf-8") as f:
        updated = json.load(f)
    assert updated["lab_role"] == "base"

    # create_clone should work without NameError on uuid4
    clone_cfg = create_clone(name="gpu_node", desc="remote test")
    assert clone_cfg["clone_id"].startswith("cl_")

    # init_clone should succeed without KeyError on data_path
    remote_data = tmp_path / "remote_lab"
    remote_comp = tmp_path / "remote_comps"
    remote_settings_path = init_clone(clone_cfg, str(remote_data), str(remote_comp))
    assert os.path.exists(remote_settings_path)

    # TransferContext.map_cnfg should map both loc and src without TypeError
    transfers_dir = remote_data / "Transfers"
    tx_id = "tx_001"
    (transfers_dir / tx_id).mkdir(parents=True, exist_ok=True)
    (transfers_dir / "transfer_config.json").write_text(
        json.dumps({"active_transfer_id": tx_id, "history": [], "ppl_to_transfer": {"p1": tx_id}}),
        encoding="utf-8",
    )
    (transfers_dir / tx_id / "transfer.json").write_text(
        json.dumps(
            {
                "loc_map": {"old.Mod": "new.Mod"},
                "path_map": {"/orig/data": "data"},
            }
        ),
        encoding="utf-8",
    )

    tc = TransferContext()
    remapped = tc.map_cnfg(
        {
            "pplid": "p1",
            "workflow": {"loc": "old.Mod", "args": {"data_src": "/orig/data/file.csv"}},
            "args": {},
        }
    )
    assert remapped["workflow"]["loc"] == "new.Mod"
    assert isinstance(remapped["workflow"]["args"]["data_src"], str)
    assert remapped["workflow"]["args"]["data_src"].endswith("/Transfers/tx_001/payload/data/file.csv")


def test_corrupt_ppl_cleans_fk_rows_and_files(lab_project, capsys):
    p = PipeLine()
    p.new(pplid="ppl_bad", args=_make_cfg(val=5))
    p.prepare()
    p.run()

    logid = get_shared_data()["logid"]
    with Db(str(lab_project["data_path"] / "ppls.db")) as db:
        db.execute("INSERT INTO runnings (pplid, logid) VALUES (?, ?)", ("ppl_bad", logid))

    with patch("builtins.input", return_value="ppl_bad"):
        corrupt_ppl("ppl_bad")

    out = capsys.readouterr().out
    assert "corrupted" in out
    assert "ppl_bad" not in get_ppls()
    assert not (lab_project["data_path"] / "Configs" / "ppl_bad.json").exists()
    assert not (lab_project["data_path"] / "Results" / "ppl_bad_result.txt").exists()


def test_get_caller_without_ipykernel(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name.startswith("ipykernel"):
            raise ModuleNotFoundError("No module named 'ipykernel'")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr(sys, "argv", ["train.py"])
    assert get_caller() == "script:train.py"


def test_component_setup_invalid_args_clean_stderr(capsys):
    class StrictComp(Component):
        def __init__(self):
            super().__init__()
            self.args = {"required_key"}

        def _setup(self, args, P=None):
            pass

    comp = StrictComp()
    with pytest.raises(ValueError):
        comp.setup({})

    captured = capsys.readouterr()
    assert "NoneType: None" not in captured.err
