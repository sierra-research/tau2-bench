"""Opt-in banking corpus corrections. Published regional bindings hash the domain code."""

from tau2.data_model.benchmark import BenchmarkRunInfo
from tau2.data_model.tasks import Task
from tau2.domains.banking_knowledge.data_model import KnowledgeBase, TransactionalDB
from tau2.environment.environment import Environment
from tau2.utils.artifacts import content_digest

BUSINESS_SAVINGS_REVISION = "business-savings-v1"
_BUSINESS_SAVINGS_DOCUMENT = "doc_bank_accounts_bank_accounts_(general)_004"
_SOURCE_DOCUMENT_SHA256 = (
    "3f35b34045ff52573939a42a40bae7e700e6b403cc239f080e66f94d51db8908"
)


def _require_known_revision(revision: str) -> None:
    if revision != BUSINESS_SAVINGS_REVISION:
        raise ValueError(
            f"Unknown banking knowledge revision {revision!r}; use "
            f"{BUSINESS_SAVINGS_REVISION!r} with --benchmark none"
        )


def validate_knowledge_revision(
    revision: str,
    *,
    domain: str,
    language: str | None,
    benchmark: BenchmarkRunInfo | None,
) -> None:
    """Allow the business-savings correction only for custom English banking runs."""
    _require_known_revision(revision)
    if domain != "banking_knowledge" or language != "en" or benchmark is not None:
        raise ValueError(
            f"{revision} requires --domain banking_knowledge --language en --benchmark none"
        )


def apply_knowledge_revision(
    knowledge_base: KnowledgeBase, revision: str | None
) -> KnowledgeBase:
    """Apply the named correction to the selected corpus without mutating it."""
    if revision is None:
        return knowledge_base
    _require_known_revision(revision)

    document = knowledge_base.get_document(_BUSINESS_SAVINGS_DOCUMENT)
    if document is None or content_digest(document) != _SOURCE_DOCUMENT_SHA256:
        raise ValueError(
            f"{revision} requires the published {_BUSINESS_SAVINGS_DOCUMENT}"
        )

    corrected = document.content.replace(
        "Set account_type to 'savings'.", "Set account_type to 'business_savings'.", 1
    )
    documents = knowledge_base.documents.copy()
    documents[document.id] = document.model_copy(update={"content": corrected})
    return knowledge_base.model_copy(update={"documents": documents})


def get_banking_environment(
    db: TransactionalDB | None = None,
    retrieval_variant: str | None = None,
    retrieval_kwargs: dict | None = None,
    task: Task | None = None,
    solo_mode: bool = False,
    read_log_allowlist: set | None = None,
    knowledge_base: KnowledgeBase | None = None,
) -> Environment:
    """Resolve a requested corpus revision before constructing the banking environment."""
    from tau2.domains.banking_knowledge.environment import (
        get_environment,
        get_knowledge_base,
    )

    options = dict(retrieval_kwargs or {})
    revision = options.pop("knowledge_revision", None)
    if revision is not None:
        if knowledge_base is None:
            knowledge_base = get_knowledge_base()
        knowledge_base = apply_knowledge_revision(knowledge_base, revision)

    return get_environment(
        db=db,
        retrieval_variant=retrieval_variant,
        retrieval_kwargs=options,
        task=task,
        solo_mode=solo_mode,
        read_log_allowlist=read_log_allowlist,
        knowledge_base=knowledge_base,
    )
