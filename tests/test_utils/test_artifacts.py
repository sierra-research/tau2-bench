from pathlib import Path

import pytest
from pydantic import BaseModel

from tau2.utils.artifacts import write_artifact


class Draft(BaseModel):
    value: str


def test_write_artifact_cleans_up_without_overwriting(tmp_path: Path):
    output = tmp_path / "draft.json"
    original = Draft(value="first")
    assert write_artifact(original, output)
    before = output.read_bytes()
    assert Draft.model_validate_json(before) == original

    assert not write_artifact(original, output)
    with pytest.raises(FileExistsError, match="Artifact already exists"):
        write_artifact(Draft(value="other"), output)

    assert output.read_bytes() == before
    assert list(tmp_path.iterdir()) == [output]
