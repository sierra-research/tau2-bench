from types import SimpleNamespace

from tau2.runner import batch


class _Config:
    def __init__(self, language, max_concurrency, log_level):
        self.language = language
        self.max_concurrency = max_concurrency
        self.log_level = log_level
        self.num_trials = 1

    def validate(self):
        pass


class _Logger:
    def __init__(self):
        self.levels = []

    def remove(self):
        pass

    def add(self, _sink, level):
        self.levels.append(level)


class _Monitor:
    def __init__(self, *args, **kwargs):
        pass

    def start(self):
        pass

    def stop(self):
        pass


class _Console:
    console = SimpleNamespace(print=lambda *args, **kwargs: None)

    @staticmethod
    def display_run_config(_config):
        pass

    @staticmethod
    def display_agent_metrics(_metrics):
        pass


def test_completed_saved_cell_does_not_set_slots_or_log_level(monkeypatch):
    """A finished cell left unnamed by a resume must not set shared limits."""
    from tau2.runner import controller

    en = _Config("en", max_concurrency=8, log_level="ERROR")
    pt = _Config("pt", max_concurrency=1, log_level="DEBUG")
    preps = {
        "en": SimpleNamespace(
            config=en,
            tasks=["0"],
            done_runs={"0"},
            units=[],
            simulation_results=None,
            run_id="en",
        ),
        "pt": SimpleNamespace(
            config=pt,
            tasks=["0"],
            done_runs=set(),
            units=["unit"],
            simulation_results=None,
            run_id="pt",
        ),
    }

    fake_logger = _Logger()
    calls = {}
    monkeypatch.setattr(batch, "logger", fake_logger)
    monkeypatch.setattr(batch, "ConsoleDisplay", _Console)
    monkeypatch.setattr(batch, "Text", lambda *a, **k: None)
    monkeypatch.setattr(batch, "StatusMonitor", _Monitor)
    monkeypatch.setattr(batch, "compute_metrics", lambda _results: {})
    monkeypatch.setattr(batch, "_load_run_tasks", lambda c: preps[c.language].tasks)
    monkeypatch.setattr(
        batch,
        "_run_save_paths",
        lambda c: (preps[c.language].run_id, None, None, "json"),
    )
    monkeypatch.setattr(
        batch, "prepare_batch", lambda config, tasks, **kw: preps[config.language]
    )
    monkeypatch.setattr(
        controller,
        "drive_batches",
        lambda _preps, **kw: calls.update(kw),
    )

    batch.run_domains([en, pt], workers=1)

    assert calls["slots"] == 1
    assert fake_logger.levels[-1] == "DEBUG"
