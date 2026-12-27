"""Replay Retail task 98 with the same exchanges refunded to the other card."""

import argparse
import csv
import sys
from pathlib import Path

from loguru import logger

from tau2.data_model.simulation import Results, SimulationRun
from tau2.data_model.tasks import Action, StructuredUserInstructions, Task
from tau2.domains.retail.data_model import CreditCard, RetailDB
from tau2.domains.retail.environment import get_environment
from tau2.domains.retail.utils import RETAIL_DB_PATH
from tau2.evaluator.evaluator_env import EnvironmentEvaluator

TASK_ID = "98"
REQUEST = "the other card as payment or refund method"


def _other_card(action: Action, db: RetailDB) -> CreditCard:
    """Resolve 'other' only when the order and the customer's wallet agree."""
    order = db.orders[action.arguments["order_id"]]
    charged = {
        entry.payment_method_id
        for entry in order.payment_history
        if entry.transaction_type == "payment"
    }
    if charged != {action.arguments["payment_method_id"]}:
        raise ValueError("Expected the reference to use the original payment method")
    alternatives = [
        method
        for method in db.users[order.user_id].payment_methods.values()
        if isinstance(method, CreditCard) and method.id not in charged
    ]
    if len(alternatives) != 1:
        raise ValueError(f"No unique alternative card for {order.order_id}")
    return alternatives[0]


def corrected_task(task: Task) -> Task:
    """Apply the proposed correction to a copy of the recorded or current task."""
    candidate = task.model_copy(deep=True)
    instructions = candidate.user_scenario.instructions
    criteria = candidate.evaluation_criteria
    if (
        task.id != TASK_ID
        or not isinstance(instructions, StructuredUserInstructions)
        or instructions.domain != "retail"
        or instructions.reason_for_call.count(REQUEST) != 1
        or criteria is None
    ):
        raise ValueError("Expected the original Retail task 98 confirmation request")

    exchanges = [
        action
        for action in criteria.actions or []
        if action.name == "exchange_delivered_order_items"
    ]
    if len(exchanges) != 2 or len({a.arguments["order_id"] for a in exchanges}) != 2:
        raise ValueError("Expected exchanges on two separate orders")
    db = RetailDB.load(RETAIL_DB_PATH)
    card, other = (_other_card(action, db) for action in exchanges)
    if card != other:
        raise ValueError("The two orders do not share an alternative card")

    instructions.reason_for_call = instructions.reason_for_call.replace(
        REQUEST,
        f"the {card.brand.title()} ending in {card.last_four} for both exchanges",
    )
    for action in exchanges:
        action.arguments["payment_method_id"] = card.id
    return candidate


def compare(
    simulation: SimulationRun, original: Task, candidate: Task
) -> tuple[bool, bool]:
    """Score the same recorded tool calls twice, checking the baseline first."""
    if simulation.task_id != original.id or candidate.id != original.id:
        raise ValueError("Both references must match the recorded task ID")
    if not simulation.messages or simulation.ticks is not None:
        raise ValueError("Expected a text trajectory with recorded messages")
    if simulation.reward_info is None or simulation.reward_info.db_check is None:
        raise ValueError("The recording has no database check to reproduce")

    messages = simulation.messages

    def matches(task: Task) -> bool:
        reward = EnvironmentEvaluator.calculate_reward(
            environment_constructor=get_environment,
            task=task,
            full_trajectory=messages,
        )
        if reward.db_check is None:
            raise ValueError(f"Missing DB check for task {task.id}")
        return reward.db_check.db_match

    baseline = matches(original)
    if baseline != simulation.reward_info.db_check.db_match:
        raise ValueError(
            f"Could not reproduce the recorded DB check for {simulation.id}"
        )
    return baseline, matches(candidate)


def main() -> None:
    """Print a paired database comparison for every trial in the supplied files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "results", nargs="+", type=Path, help="Retail results JSON files"
    )
    args = parser.parse_args()
    logger.remove()
    logger.add(sys.stderr, level="WARNING")
    writer = csv.writer(sys.stdout)
    writer.writerow(["file", "trial", "recorded_reference", "corrected_reference"])
    for path in args.results:
        results = Results.load(path)
        original = next((task for task in results.tasks if task.id == TASK_ID), None)
        trials = [s for s in results.simulations if s.task_id == TASK_ID]
        if (
            results.info.environment_info.domain_name != "retail"
            or original is None
            or not trials
        ):
            parser.error(f"{path} does not contain Retail task {TASK_ID} trials")
        candidate = corrected_task(original)
        for trial in trials:
            before, after = compare(trial, original, candidate)
            writer.writerow([path.name, trial.trial, int(before), int(after)])


if __name__ == "__main__":
    main()
