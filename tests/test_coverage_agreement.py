"""The coverage reads of a run, compared with human grades part by part."""

import importlib.util
import json
from pathlib import Path

import pytest

from lms.artifacts import Artifact, ArtifactLibrary

ROOT = Path(__file__).parent.parent
_SPEC = importlib.util.spec_from_file_location(
    "coverage_agreement", ROOT / "scripts" / "coverage_agreement.py"
)
assert _SPEC and _SPEC.loader
agreement = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(agreement)

Q4_003T = json.loads((ROOT / "tests/fixtures/q4_003t_artifact.json").read_text())
D4_READ = {"opening": True, "(1)": False, "(2)": True}


def _run(tmp_path: Path, reads: dict[str, dict[str, bool] | None]) -> Path:
    """A run folder whose verified artifacts carry the given coverage reads."""
    library = ArtifactLibrary()
    for artifact_id, coverage in reads.items():
        fields = Q4_003T["artifact"] | {"id": artifact_id, "coverage": coverage}
        library.add(Artifact.from_dict(fields))
    library.save(tmp_path / "artifacts.json")
    return tmp_path


def _report(tmp_path: Path, reads: dict, grades: dict, capsys) -> str:
    d4 = tmp_path / "d4_coverage.json"
    d4.write_text(json.dumps(grades))
    agreement.main(["--run", str(_run(tmp_path, reads)), "--d4", str(d4)])
    return capsys.readouterr().out


def test_agreement_is_counted_per_part(tmp_path: Path, capsys: pytest.CaptureFixture):
    reads = {"Same-00000001": D4_READ, "Differs-00000002": D4_READ | {"(1)": True}}
    out = _report(tmp_path, reads, dict.fromkeys(reads, D4_READ), capsys)

    assert "opening  2/2" in out
    assert "(1)      1/2" in out
    assert "(2)      2/2" in out
    # Each artifact's read is shown beside its grade.
    assert "003T Same: model opening ✓ (1) ✗ (2) ✓ | D4 opening ✓ (1) ✗ (2) ✓" in out
    assert "003T Differs (1): model covered, D4 missing" in out


def test_what_cannot_be_compared_is_listed_not_counted(
    tmp_path: Path, capsys: pytest.CaptureFixture
):
    reads = {
        "Read-00000001": D4_READ,
        "Unread-00000002": None,
        "Ungraded-00000003": D4_READ,
        "Relabelled-00000004": {"whole": True},
    }
    grades = {name: D4_READ for name in reads if not name.startswith("Ungraded")}
    out = _report(tmp_path, reads, grades, capsys)

    assert "opening  1/1" in out
    assert "003T Unread: not read by the model" in out
    assert "003T Ungraded: no D4 grade" in out
    assert "003T Relabelled: parts differ (model: whole; D4: opening, (1), (2))" in out
