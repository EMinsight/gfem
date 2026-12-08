"""The 3D band-pass tutorial's run record and committed outputs.

The page (docs/tutorials/bandpass3d.ipynb) reads data/bandpass3d.{json,npz},
written by tools/bandpass3d_run.py, and solves nothing: it refuses a record
whose script hashes differ from the scripts'. This checks the record's schema
and size, that the committed record is the current scripts', and the
committed notebook's outputs; no solve.
"""

import hashlib
import json
import re
from pathlib import Path

import bandpass3d_run as run
import numpy as np
import pytest

ROOT = Path(__file__).parents[2]
NOTEBOOK = ROOT / "docs" / "tutorials" / "bandpass3d.ipynb"
DATA = NOTEBOOK.parent / "data"

# The record's solver outputs, typed here, not read back from the script,
# so a drift in either is a failure.
NPZ_KEYS = [
    *("missed_history", "t_in_history", "t_out_history", "fill_history"),
    *("beta_history", "samples_history", "seconds_history", "band_wavelengths"),
    *("sample_frequencies", "samples_converged", "rho_start", "rho_final"),
    *("snapshots", "last", "final", "spectrum_wavelengths"),
    *("s_final", "s_last", "s_straight", "s_check", "check_wavelengths"),
    *("n_samples_final", "n_samples_last", "n_samples_straight"),
    *("converged_final", "converged_last", "converged_straight"),
    *("map_wavelengths", "map_pass", "map_stop", "map_x", "map_y"),
    *("eroded", "nominal", "dilated", "s_eroded", "s_nominal", "s_dilated"),
    *("n_samples_eroded", "n_samples_nominal", "n_samples_dilated"),
    *("converged_eroded", "converged_nominal", "converged_dilated"),
    *("s_final_fine", "n_samples_fine", "converged_fine"),
    *("s_final_full", "n_samples_full", "converged_full"),
]
STAGES = ("optimize", "spectrum", "robust", "fine", "full")


def _record():
    """A record with every key the schema asks for, and small arrays."""
    record = {
        "profile": "smoke",
        "provenance": dict.fromkeys(run.PROVENANCE_KEYS, ""),
        "settings": run.settings(run.PROFILES["smoke"], {}),
        "observations": {
            stage: dict.fromkeys(run.OBSERVATION_KEYS, 0.0) for stage in STAGES
        },
    }
    return record, {key: np.zeros(3) for key in NPZ_KEYS}


def test_the_record_holds_exactly_the_listed_keys(tmp_path):
    record, arrays = _record()
    run.write_record(record, arrays, tmp_path)
    loaded = json.loads((tmp_path / "bandpass3d.json").read_text())
    assert set(loaded) == {"profile", "provenance", "settings", "observations"}
    assert set(loaded["observations"]) == set(STAGES)
    with np.load(tmp_path / "bandpass3d.npz") as npz:
        assert sorted(npz.files) == sorted(NPZ_KEYS)
    del arrays["s_check"]
    with pytest.raises(ValueError, match="s_check"):
        run.write_record(record, arrays, tmp_path / "again")
    assert not (tmp_path / "again").exists()


def test_a_record_over_1_mb_is_refused(tmp_path):
    record, arrays = _record()
    # 1.6 MB, incompressible
    arrays["map_pass"] = np.random.default_rng(0).random(200_000)
    with pytest.raises(ValueError, match="over 1000000"):
        run.write_record(record, arrays, tmp_path)
    assert not list(tmp_path.iterdir())


def test_the_settings_give_the_model_as_built():
    settings = run.settings(run.PROFILES["full"], {})
    geometry = settings["geometry"]
    assert geometry["design_half_size_um"] == [2.5, 1.25]
    assert geometry["box_half_size_um"] == [3.5, 2.25]
    assert geometry["port_window_half_width_um"] == 1.75
    assert settings["band_um"] == [1.3, 1.8, 51, 101]
    assert settings["pass_band_um"] == pytest.approx([1.5, 1.6])
    assert settings["schedule"]["iterations"] == 60
    assert settings["order"] == 2
    json.dumps(settings)


@pytest.fixture(scope="module")
def record():
    return json.loads((DATA / "bandpass3d.json").read_text())


def test_the_committed_record_is_a_full_run_of_the_current_scripts(record):
    assert record["profile"] == "full"
    for script, recorded in record["provenance"]["sha256"].items():
        current = hashlib.sha256((ROOT / script).read_bytes()).hexdigest()
        assert current == recorded, f"{script} changed: rerun `just bandpass3d-data`"
    assert sorted(record["provenance"]["sha256"]) == sorted(run.SCRIPTS)
    with np.load(DATA / "bandpass3d.npz") as npz:
        assert sorted(npz.files) == sorted(NPZ_KEYS)


def test_the_committed_record_is_under_1_mb():
    total = sum((DATA / name).stat().st_size for name in run.RECORD)
    assert total < run.MAX_RECORD_BYTES


@pytest.fixture(scope="module")
def cells():
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]


def _source(cell):
    return "".join(cell["source"])


def _code(cells):
    return [c for c in cells if c["cell_type"] == "code"]


def test_the_page_checks_the_record_before_reading_it(cells):
    first = _source(_code(cells)[0])
    assert "sha256" in first
    assert "bandpass3d-data" in first
    assert '"full"' in first


def test_the_committed_run_reached_the_closing_cell(cells):
    code = _code(cells)
    assert all(c["execution_count"] is not None for c in code), "not executed"
    errors = [o for c in code for o in c["outputs"] if o["output_type"] == "error"]
    assert errors == []
    streams = [o for c in code for o in c["outputs"] if o.get("name") == "stderr"]
    assert streams == [], "stderr in the committed outputs fails the docs build"
    assert "all quoted numbers match the record" in "".join(
        "".join(o.get("text", "")) for o in code[-1]["outputs"]
    )


def test_the_closing_cell_asserts_the_checks(cells):
    closing = _source(_code(cells)[-1])
    for name in ("missed", "robust|eroded", "full", "fine", "d_sweep", "counts"):
        assert re.search(rf"\b(?:{name})", closing), name


def test_the_page_names_no_other_solver_or_vendor(cells):
    text = " ".join(_source(c) for c in cells).lower()
    # A rounded speed of light in code cells is caught by test_speed_of_light.
    for word in ("palace", "tidy3d", "flexcompute", "photonforge"):
        assert word not in text, word


def test_the_page_links_the_adaptive_sweep_recipe(cells):
    text = " ".join(_source(c) for c in cells)
    assert "../recipes/adaptive-sweep-gradient" in text
    assert (ROOT / "docs" / "recipes" / "adaptive-sweep-gradient.md").is_file()
