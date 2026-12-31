"""The opt-in business savings revision is isolated from published runs."""

import re

import pytest

from tau2.data_model.simulation import TextRunConfig
from tau2.domains.banking_knowledge.data_model import TransactionalDB
from tau2.domains.banking_knowledge.environment import get_knowledge_base
from tau2.domains.banking_knowledge.tools import KnowledgeTools
from tau2.knowledge import embeddings_cache
from tau2.knowledge.corpus import BUSINESS_SAVINGS_REVISION, apply_knowledge_revision
from tau2.multilingual.runtime import validate_language_resume
from tau2.runner.batch import _load_run_tasks, prepare_batch
from tau2.runner.build import _build_env_kwargs, build_environment
from tau2.runner.presets import BenchmarkRequest, resolve_benchmark

DOCUMENT_ID = "doc_bank_accounts_bank_accounts_(general)_004"
ORIGINAL = "Set account_type to 'savings'."
CORRECTED = "Set account_type to 'business_savings'."


def test_revision_changes_only_the_opening_instruction():
    published = get_knowledge_base()
    revised = apply_knowledge_revision(published, BUSINESS_SAVINGS_REVISION)
    old = published.documents[DOCUMENT_ID]
    assert old.content.count(ORIGINAL) == 1
    expected = dict(published.documents)
    expected[DOCUMENT_ID] = old.model_copy(
        update={"content": old.content.replace(ORIGINAL, CORRECTED)}
    )
    assert revised.documents == expected
    with pytest.raises(ValueError, match="requires the published"):
        apply_knowledge_revision(revised, BUSINESS_SAVINGS_REVISION)


@pytest.mark.parametrize(
    ("revision", "opened_types"),
    [(None, []), (BUSINESS_SAVINGS_REVISION, ["business_savings"])],
)
def test_following_the_procedure_for_a_business_checking_customer(
    revision, opened_types
):
    kb = apply_knowledge_revision(get_knowledge_base(), revision)
    argument = re.search(
        r"Set account_type to '([^']+)'", kb.documents[DOCUMENT_ID].content
    )
    assert argument
    db = TransactionalDB()
    accounts = db.accounts.data
    accounts["existing"] = dict(
        user_id="customer",
        account_type="business_checking",
        status="OPEN",
        date_opened="01/01/2025",
        current_holdings="500.00",
    )
    KnowledgeTools(db).open_bank_account_4821(
        "customer", argument.group(1), "Silver Plus Saver Account"
    )
    assert [
        account["account_type"]
        for key, account in accounts.items()
        if key != "existing"
    ] == opened_types


@pytest.mark.parametrize(
    ("domain", "language", "revision", "error"),
    [
        ("banking_knowledge", "en", "typo", "Unknown banking knowledge revision"),
        ("banking_knowledge", "es", BUSINESS_SAVINGS_REVISION, "--language en"),
        ("retail", "en", BUSINESS_SAVINGS_REVISION, "--domain banking_knowledge"),
    ],
)
def test_rejects_unsupported_revision(domain, language, revision, error):
    with pytest.raises(ValueError, match=error):
        TextRunConfig(
            domain=domain,
            language=language,
            retrieval_config_kwargs={"knowledge_revision": revision},
        ).validate()


def test_released_plan_rejects_a_later_revision_override(tmp_path):
    (config,) = resolve_benchmark(
        BenchmarkRequest(preset="banking", languages=["en"], output=tmp_path)
    ).configs
    config.retrieval_config_kwargs = {"knowledge_revision": BUSINESS_SAVINGS_REVISION}
    with pytest.raises(ValueError, match="--benchmark none"):
        config.validate()


def test_corpus_revision_warms_the_same_documents_as_the_saved_policy(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(embeddings_cache, "_docs_cache", None)
    monkeypatch.setattr(
        embeddings_cache, "_global_cache", embeddings_cache.EmbeddingsCache(tmp_path)
    )
    warmed = []
    warm_kb_cache = embeddings_cache.warm_kb_cache

    def record_warmup(*args, **kwargs):
        documents = warm_kb_cache(*args, **kwargs)
        warmed.append(
            next(doc["text"] for doc in documents if doc["id"] == DOCUMENT_ID)
        )
        return documents

    monkeypatch.setattr(embeddings_cache, "warm_kb_cache", record_warmup)
    infos = []
    for revision, expected, unexpected in (
        (None, ORIGINAL, CORRECTED),
        (BUSINESS_SAVINGS_REVISION, CORRECTED, ORIGINAL),
        (None, ORIGINAL, CORRECTED),
    ):
        config = TextRunConfig(
            domain="banking_knowledge",
            retrieval_config="full_kb",
            retrieval_config_kwargs={"knowledge_revision": revision}
            if revision
            else None,
            task_ids=["task_056"],
        )
        tasks = _load_run_tasks(config)
        batch = prepare_batch(config, tasks)
        info = batch.simulation_results.info
        infos.append(info)
        task = tasks[0]
        env_kwargs = _build_env_kwargs(
            config, task, language_context=info.language_tasks[task.id]
        )
        env = build_environment(config.domain, env_kwargs=env_kwargs)
        for text in (warmed[-1], info.environment_info.policy, env.get_policy()):
            assert expected in text
            assert unexpected not in text
    validate_language_resume(infos[0], infos[2])
    with pytest.raises(ValueError, match="retrieval_config_kwargs"):
        validate_language_resume(infos[0], infos[1])
