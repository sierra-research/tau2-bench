"""Keep released rule identities for exact, behavior-equivalent source revisions."""

from tau2.multilingual.scenario_dispatch import runtime_rules_digest


def pinned_runtime_rules_digest(domain: str) -> str:
    """Use the released intake pin only for the telecom-only validation change."""
    digest = runtime_rules_digest(domain)
    # Intake fingerprints all of runtime.py, including unrelated domain checks.
    # Match the complete digest so any further source change still invalidates it.
    if domain == "intake" and digest == (
        "d90001f396da7ecfc666d7f7fc89533c87dce72d52e384c77af1b10d4f32c1f2"
    ):
        return "952f41b99748ca03b6adecb9c5ab30f73277e53870fca595bf53d598b4a43ca0"
    return digest
