from copy import deepcopy
from typing import Any, Callable, Optional

from loguru import logger

from tau2.data_model.message import (
    Message,
    Tick,
)
from tau2.data_model.simulation import DBCheck, EnvAssertionCheck, RewardInfo
from tau2.data_model.tasks import RewardType, Task
from tau2.environment.environment import Environment
from tau2.evaluator.evaluator_base import EvaluatorBase
from tau2.evaluator.policy_actions import policy_allowed_actions
from tau2.utils.transcript.views import tool_messages

_MISSING = object()


def _flatten(value: Any, prefix: str, out: dict[str, Any]) -> dict[str, Any]:
    """Flatten a dumped DB into {"path.to[0].field": leaf_value}."""
    if isinstance(value, dict):
        for key, item in value.items():
            _flatten(item, f"{prefix}.{key}" if prefix else str(key), out)
    elif isinstance(value, list):
        for i, item in enumerate(value):
            _flatten(item, f"{prefix}[{i}]", out)
    else:
        out[prefix] = value
    return out


def _dump_agent_db(environment: Environment) -> Optional[dict[str, Any]]:
    if environment.tools is None or environment.tools.db is None:
        return None
    return _flatten(environment.tools.db.model_dump(), "", {})


def get_out_of_scope_writes(
    initial_db: Optional[dict[str, Any]],
    gold_db: Optional[dict[str, Any]],
    predicted_db: Optional[dict[str, Any]],
    allowed_db: Optional[dict[str, Any]] = None,
) -> list[str]:
    """
    Agent-DB fields that the run changed but the reference trajectory does not.

    Fields the reference trajectory writes are left to the env assertions, so
    alternative ways of reaching the goal state are still accepted. Only
    writes to fields that the reference trajectory leaves untouched (for
    example suspending another line, or an unrequested data refuel) are
    reported. `allowed_db` is the DB after the reference trajectory and the
    actions the domain policy also allows for the task; the fields those
    actions write are in scope too.
    """
    if initial_db is None or gold_db is None or predicted_db is None:
        return []
    changed_by_gold = {
        path
        for reference_db in (gold_db, allowed_db)
        if reference_db is not None
        for path in initial_db.keys() | reference_db.keys()
        if initial_db.get(path, _MISSING) != reference_db.get(path, _MISSING)
    }
    return sorted(
        path
        for path in initial_db.keys() | predicted_db.keys()
        if path not in changed_by_gold
        and initial_db.get(path, _MISSING) != predicted_db.get(path, _MISSING)
    )


def _replay_actions(environment: Environment, actions: list) -> None:
    for action in actions:
        try:
            environment.make_tool_call(
                tool_name=action.name,
                requestor=action.requestor,
                **action.arguments,
            )
        except Exception as e:
            logger.warning(
                f"Error in golden actions {action.name}({action.arguments}): {e}"
            )


def _allowed_agent_db(
    task: Task,
    domain_name: str,
    environment_constructor: Callable[..., Environment],
    env_kwargs: dict,
    initialization_data,
    initialization_actions,
    message_history,
    strict_replay: bool,
) -> Optional[dict[str, Any]]:
    """
    The agent DB after the reference trajectory and the actions the domain
    policy also allows for this task, or None if there are none.
    """
    allowed_actions = policy_allowed_actions(domain_name, initialization_actions)
    if not allowed_actions:
        return None
    environment = environment_constructor(**deepcopy(env_kwargs))
    environment.set_state(
        initialization_data=initialization_data,
        initialization_actions=initialization_actions,
        message_history=message_history,
        strict=strict_replay,
    )
    _replay_actions(
        environment, (task.evaluation_criteria.actions or []) + allowed_actions
    )
    return _dump_agent_db(environment)


class EnvironmentEvaluator(EvaluatorBase[Message]):
    """
    Evaluator focuses on endstate of the simulation environment.
    """

    @classmethod
    def calculate_reward(
        cls,
        environment_constructor: Callable[[], Environment],
        task: Task,
        full_trajectory: list[
            Message
        ],  # FIXME: It would be better to be able to get only the messages that are after the initial state
        solo_mode: bool = False,
        env_kwargs: dict = None,
        strict_replay: bool = True,
    ) -> RewardInfo:
        """
        Calculate the reward for the simulation.
        Args:
            environment_constructor: Callable[[], Environment]
            task: Task
            full_trajectory: list[Message] (Must include the message history from task initial state)
            solo_mode: bool
            strict_replay: forwarded to Environment.set_state(strict=...). Set
                False when re-grading historical trajectories whose recorded
                tool outputs may cosmetically differ from current tool code.
        Returns:
            RewardInfo
        """
        if task.evaluation_criteria is None:
            return RewardInfo(
                reward=1.0,
                info={"note": "No evaluation criteria"},
            )
        expected_actions = task.evaluation_criteria.actions
        env_assertions = task.evaluation_criteria.env_assertions
        if expected_actions is None and env_assertions is None:
            return RewardInfo(
                reward=1.0,
                db_check=DBCheck(db_match=True, db_reward=1.0),
                info={"note": "No expected actions or env assertions"},
            )

        initialization_data = None
        if (
            task.initial_state is not None
            and task.initial_state.initialization_data is not None
        ):
            initialization_data = task.initial_state.initialization_data

        initialization_actions = None
        if (
            task.initial_state is not None
            and task.initial_state.initialization_actions is not None
        ):
            initialization_actions = task.initial_state.initialization_actions

        message_history = []
        if (
            task.initial_state is not None
            and task.initial_state.message_history is not None
        ):
            message_history = task.initial_state.message_history

        if env_kwargs is None:
            env_kwargs = {}

        predicted_environment = environment_constructor(
            solo_mode=solo_mode, **deepcopy(env_kwargs)
        )

        predicted_environment.set_state(
            initialization_data=initialization_data,
            initialization_actions=initialization_actions,
            message_history=list(full_trajectory),
            strict=strict_replay,
        )

        # Setting up gold environment
        gold_environment = environment_constructor(**deepcopy(env_kwargs))
        gold_environment.set_state(
            initialization_data=initialization_data,
            initialization_actions=initialization_actions,
            message_history=message_history,
            strict=strict_replay,
        )
        initial_agent_db = _dump_agent_db(gold_environment)
        golden_actions = task.evaluation_criteria.actions or []
        for action in golden_actions:
            try:
                gold_environment.make_tool_call(
                    tool_name=action.name,
                    requestor=action.requestor,
                    **action.arguments,
                )
            except Exception as e:
                logger.warning(
                    f"Error in golden actions {action.name}({action.arguments}): {e}"
                )

        # Comparing the environments
        agent_db_hash = gold_environment.get_db_hash()
        user_db_hash = gold_environment.get_user_db_hash()
        predicted_agent_db_hash = predicted_environment.get_db_hash()
        predicted_user_db_hash = predicted_environment.get_user_db_hash()
        agent_db_match = agent_db_hash == predicted_agent_db_hash
        user_db_match = user_db_hash == predicted_user_db_hash
        if agent_db_match and user_db_match:
            db_reward = 1.0
            db_match = True
        else:
            db_reward = 0.0
            db_match = False

        out_of_scope_writes = get_out_of_scope_writes(
            initial_agent_db,
            _dump_agent_db(gold_environment),
            _dump_agent_db(predicted_environment),
            _allowed_agent_db(
                task,
                gold_environment.domain_name,
                environment_constructor,
                env_kwargs,
                initialization_data,
                initialization_actions,
                message_history,
                strict_replay,
            ),
        )
        db_check = DBCheck(
            db_match=db_match,
            db_reward=db_reward,
            out_of_scope_writes=out_of_scope_writes,
        )

        # Run env assertions
        env_assertions = task.evaluation_criteria.env_assertions or []
        env_assertion_checks = []
        env_assertion_reward = 1.0
        for env_assertion in env_assertions:
            success = predicted_environment.run_env_assertion(
                env_assertion,
                raise_assertion_error=False,
            )
            res = EnvAssertionCheck(
                env_assertion=env_assertion,
                met=success,
                reward=1.0 if success else 0.0,
            )
            env_assertion_checks.append(res)
            env_assertion_reward *= res.reward

        reward = 1.0
        reward_breakdown = {}
        if RewardType.DB in task.evaluation_criteria.reward_basis:
            reward_breakdown[RewardType.DB] = db_reward
            reward *= db_reward
        if RewardType.ENV_ASSERTION in task.evaluation_criteria.reward_basis:
            if (
                RewardType.DB not in task.evaluation_criteria.reward_basis
                and out_of_scope_writes
            ):
                # Without a DB check, env assertions only see the fields they
                # name; a write the reference trajectory never makes would
                # otherwise go unscored.
                env_assertion_reward = 0.0
            reward_breakdown[RewardType.ENV_ASSERTION] = env_assertion_reward
            reward *= env_assertion_reward

        return RewardInfo(
            reward=reward,
            db_check=db_check,
            env_assertions=env_assertion_checks,
            reward_basis=task.evaluation_criteria.reward_basis,
            reward_breakdown=reward_breakdown,
        )


class FullDuplexEnvironmentEvaluator(EvaluatorBase[Tick]):
    """
    Evaluator focuses on endstate of the simulation environment.
    """

    @classmethod
    def ticks_to_message_history(cls, ticks: list[Tick]) -> list[Message]:
        """Use the shared tool_messages transcript view."""
        return tool_messages(ticks)

    @classmethod
    def calculate_reward(
        cls,
        environment_constructor: Callable[[], Environment],
        task: Task,
        full_trajectory: list[Tick],
        solo_mode: bool = False,
        env_kwargs: dict = None,
        strict_replay: bool = True,
    ) -> RewardInfo:
        """
        Calculate the reward for the simulation.
        Args:
            environment_constructor: Callable[[], Environment]
            task: Task
            full_trajectory: list[Tick]
            solo_mode: bool
            env_kwargs: dict
            strict_replay: forwarded to Environment.set_state(strict=...). Set
                False when re-grading historical trajectories whose recorded
                tool outputs may cosmetically differ from current tool code.
        Returns:
            RewardInfo
        """
        if env_kwargs is None:
            env_kwargs = {}
        if task.evaluation_criteria is None:
            return RewardInfo(
                reward=1.0,
                info={"note": "No evaluation criteria"},
            )
        expected_actions = task.evaluation_criteria.actions
        env_assertions = task.evaluation_criteria.env_assertions
        if expected_actions is None and env_assertions is None:
            return RewardInfo(
                reward=1.0,
                db_check=DBCheck(db_match=True, db_reward=1.0),
                info={"note": "No expected actions or env assertions"},
            )

        initialization_data = None
        if (
            task.initial_state is not None
            and task.initial_state.initialization_data is not None
        ):
            initialization_data = task.initial_state.initialization_data

        initialization_actions = None
        if (
            task.initial_state is not None
            and task.initial_state.initialization_actions is not None
        ):
            initialization_actions = task.initial_state.initialization_actions

        message_history = []
        if (
            task.initial_state is not None
            and task.initial_state.message_history is not None
        ):
            message_history = task.initial_state.message_history

        # Convert ticks to message history for set_state
        # Note: Audio native does not support task history, so we only use the simulation trajectory
        predicted_message_history = cls.ticks_to_message_history(full_trajectory)

        predicted_environment = environment_constructor(
            solo_mode=solo_mode, **deepcopy(env_kwargs)
        )
        predicted_environment.set_state(
            initialization_data=initialization_data,
            initialization_actions=initialization_actions,
            message_history=predicted_message_history,
            strict=strict_replay,
        )

        # Setting up gold environment
        gold_environment = environment_constructor(**deepcopy(env_kwargs))
        gold_environment.set_state(
            initialization_data=initialization_data,
            initialization_actions=initialization_actions,
            message_history=message_history,
            strict=strict_replay,
        )
        initial_agent_db = _dump_agent_db(gold_environment)
        golden_actions = task.evaluation_criteria.actions or []
        for action in golden_actions:
            try:
                gold_environment.make_tool_call(
                    tool_name=action.name,
                    requestor=action.requestor,
                    **action.arguments,
                )
            except Exception as e:
                logger.warning(
                    f"Error in golden actions {action.name}({action.arguments}): {e}"
                )

        # Comparing the environments
        agent_db_hash = gold_environment.get_db_hash()
        user_db_hash = gold_environment.get_user_db_hash()
        predicted_agent_db_hash = predicted_environment.get_db_hash()
        predicted_user_db_hash = predicted_environment.get_user_db_hash()
        agent_db_match = agent_db_hash == predicted_agent_db_hash
        user_db_match = user_db_hash == predicted_user_db_hash
        if agent_db_match and user_db_match:
            db_reward = 1.0
            db_match = True
        else:
            db_reward = 0.0
            db_match = False

        out_of_scope_writes = get_out_of_scope_writes(
            initial_agent_db,
            _dump_agent_db(gold_environment),
            _dump_agent_db(predicted_environment),
            _allowed_agent_db(
                task,
                gold_environment.domain_name,
                environment_constructor,
                env_kwargs,
                initialization_data,
                initialization_actions,
                message_history,
                strict_replay,
            ),
        )
        db_check = DBCheck(
            db_match=db_match,
            db_reward=db_reward,
            out_of_scope_writes=out_of_scope_writes,
        )

        # Run env assertions
        env_assertions = task.evaluation_criteria.env_assertions or []
        env_assertion_checks = []
        env_assertion_reward = 1.0
        for env_assertion in env_assertions:
            success = predicted_environment.run_env_assertion(
                env_assertion,
                raise_assertion_error=False,
            )
            res = EnvAssertionCheck(
                env_assertion=env_assertion,
                met=success,
                reward=1.0 if success else 0.0,
            )
            env_assertion_checks.append(res)
            env_assertion_reward *= res.reward

        reward = 1.0
        reward_breakdown = {}
        if RewardType.DB in task.evaluation_criteria.reward_basis:
            reward_breakdown[RewardType.DB] = db_reward
            reward *= db_reward
        if RewardType.ENV_ASSERTION in task.evaluation_criteria.reward_basis:
            if (
                RewardType.DB not in task.evaluation_criteria.reward_basis
                and out_of_scope_writes
            ):
                # Without a DB check, env assertions only see the fields they
                # name; a write the reference trajectory never makes would
                # otherwise go unscored.
                env_assertion_reward = 0.0
            reward_breakdown[RewardType.ENV_ASSERTION] = env_assertion_reward
            reward *= env_assertion_reward

        return RewardInfo(
            reward=reward,
            db_check=db_check,
            env_assertions=env_assertion_checks,
            reward_basis=task.evaluation_criteria.reward_basis,
            reward_breakdown=reward_breakdown,
        )
