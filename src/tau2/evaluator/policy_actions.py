"""
Actions a domain policy allows on top of a task's reference trajectory.

The environment evaluator does not require these actions and they do not
change the target DB hash, but the DB fields they write are not reported as
out-of-scope writes.
"""

from typing import Callable, Optional

from tau2.data_model.tasks import Action, EnvFunctionCall


def _telecom_overdue_bill(
    initialization_actions: list[EnvFunctionCall],
) -> list[Action]:
    """
    A line suspended for an overdue bill may be fixed before transferring: the
    policy lets the agent take the overdue payment and, unless the contract has
    ended, resume the line, even when the reference trajectory only transfers
    (for example when the SIM is also locked).
    """
    actions = []
    for call in initialization_actions:
        if getattr(call, "func_name", None) != "suspend_line_for_overdue_bill":
            continue
        args = call.arguments
        actions += [
            Action(
                action_id="policy_send_payment_request",
                requestor="assistant",
                name="send_payment_request",
                arguments={
                    "customer_id": args["customer_id"],
                    "bill_id": args["new_bill_id"],
                },
            ),
            Action(
                action_id="policy_make_payment",
                requestor="user",
                name="make_payment",
                arguments={},
            ),
        ]
        if not args.get("contract_ended", False):
            actions.append(
                Action(
                    action_id="policy_resume_line",
                    requestor="assistant",
                    name="resume_line",
                    arguments={
                        "customer_id": args["customer_id"],
                        "line_id": args["line_id"],
                    },
                )
            )
    return actions


POLICY_ALLOWED_ACTIONS: dict[str, Callable[[list[EnvFunctionCall]], list[Action]]] = {
    "telecom": _telecom_overdue_bill,
    # same tasks and main policy, with the workflow tech-support manual
    "telecom-workflow": _telecom_overdue_bill,
}


def policy_allowed_actions(
    domain_name: str, initialization_actions: Optional[list[EnvFunctionCall]]
) -> list[Action]:
    """The policy-allowed extra actions for a task in `domain_name`."""
    rule = POLICY_ALLOWED_ACTIONS.get(domain_name)
    if rule is None or not initialization_actions:
        return []
    return rule(list(initialization_actions))
