from unittest.mock import Mock

import pandas as pd
import pytest

from tau2.metrics.agent_metrics import get_tasks_pass_hat_k


def test_pass_hat_k_uses_each_tasks_trial_count_and_first_metadata():
    # The shorter task limits k to two. The other task still has three
    # trials in each denominator, even when the rows have duplicate indices.
    frame = pd.DataFrame(
        {
            "task_id": ["b", "a", "b", "b", "a"],
            "termination_reason": ["user_stop"] * 5,
            "reward": [1.0, 0.0, 1.0, 0.0, 1.0],
            "info_num_trials": [3] * 5,
            "task_num_actions": [7, 3, 7, 7, 3],
            "task_num_agent_actions": [5, 2, 5, 5, 2],
            "task_num_user_actions": [2, 1, 2, 2, 1],
        },
        index=[1, 1, 2, 3, 2],
    )
    results = Mock()
    results.to_df.return_value = frame
    scores = get_tasks_pass_hat_k(results)
    assert scores.index.tolist() == ["a", "b"]
    assert scores["task_num_actions"].tolist() == [3, 7]
    assert scores["pass^1"].tolist() == pytest.approx([1 / 2, 2 / 3])
    assert scores["pass^2"].tolist() == pytest.approx([0, 1 / 3])
    assert "pass^3" not in scores
