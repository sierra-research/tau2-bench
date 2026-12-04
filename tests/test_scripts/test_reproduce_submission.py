"""secret_map validation in the Reproduce Submission workflow script."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / ".github"
    / "scripts"
    / "reproduce_submission.py"
)
_spec = importlib.util.spec_from_file_location("reproduce_submission", SCRIPT)
rs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rs)


@pytest.mark.parametrize(
    "value, requested, expected",
    [
        ("", [], {}),
        (
            "ATOMS_TAU_WS_URL=SUBMISSION_SECRET_1 ATOMS_TAU_API_KEY=SUBMISSION_SECRET_2",
            [],
            {
                "ATOMS_TAU_API_KEY": "SUBMISSION_SECRET_2",
                "ATOMS_TAU_WS_URL": "SUBMISSION_SECRET_1",
            },
        ),
        (
            "A=SUBMISSION_SECRET_4,B_2=SUBMISSION_SECRET_3",
            ["RESIA_API_KEY"],
            {"A": "SUBMISSION_SECRET_4", "B_2": "SUBMISSION_SECRET_3"},
        ),
        # An allowlisted name that the run does not request may be a target.
        (
            "GEMINI_API_KEY=SUBMISSION_SECRET_1",
            [],
            {"GEMINI_API_KEY": "SUBMISSION_SECRET_1"},
        ),
    ],
)
def test_secret_map_accepted(value, requested, expected):
    assert rs.parse_secret_map(value, requested) == expected


@pytest.mark.parametrize(
    "value, requested",
    [
        ("ATOMS_TAU_API_KEY", []),
        ("ATOMS_TAU_API_KEY=", []),
        ("=SUBMISSION_SECRET_1", []),
        ("A=B=SUBMISSION_SECRET_1", []),
        ("ATOMS_TAU_API_KEY=SUBMISSION_SECRET_5", []),
        ("ATOMS_TAU_API_KEY=OPENAI_API_KEY", []),
        ("atoms_key=SUBMISSION_SECRET_1", []),
        ("1KEY=SUBMISSION_SECRET_1", []),
        ("_KEY=SUBMISSION_SECRET_1", []),
        ("KEY-1=SUBMISSION_SECRET_1", []),
        ("https_proxy=SUBMISSION_SECRET_1", []),
        ("A=SUBMISSION_SECRET_1 A=SUBMISSION_SECRET_2", []),
        ("A=SUBMISSION_SECRET_1 B=SUBMISSION_SECRET_1", []),
        ("RESIA_API_KEY=SUBMISSION_SECRET_1", ["RESIA_API_KEY"]),
        *(
            (f"{name}=SUBMISSION_SECRET_1", [])
            for name in (
                "OPENAI_API_KEY",
                "ELEVENLABS_API_KEY",
                "PATH",
                "HOME",
                "PYTHONPATH",
                "LD_PRELOAD",
                "UV_INDEX_URL",
                "VIRTUAL_ENV",
                "LITELLM_LOCAL_MODEL_COST_MAP",
                "GITHUB_TOKEN",
                "RUNNER_TEMP",
                "ACTIONS_RUNTIME_TOKEN",
                "SSL_CERT_FILE",
                "REQUESTS_CA_BUNDLE",
                "CURL_CA_BUNDLE",
                "HTTP_PROXY",
                "HTTPS_PROXY",
                "NO_PROXY",
                "SUBMISSION_SECRET_2",
            )
        ),
    ],
)
def test_secret_map_rejected(value, requested):
    with pytest.raises(rs.InputError):
        rs.parse_secret_map(value, requested)
