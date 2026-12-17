"""Provider-side write constraints for telecom support tasks."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from math import isfinite

from tau2.data_model.message import Message, ToolCall, ToolMessage
from tau2.data_model.tasks import RewardType, Task
from tau2.domains.telecom.data_model import BillStatus, Line, LineStatus
from tau2.domains.telecom.environment import TelecomEnvironment
from tau2.environment.environment import Environment

# The bundled support policy limits data refueling to 2 GB. Split purchases
# may accumulate small floating point errors in the simulated database.
_MAX_REFUEL_GB = 2.0
_ROUNDING_GB = 1e-12


class TelecomWriteScope:
    """Check observed effects without requiring a particular sequence of calls."""

    @classmethod
    def for_task(
        cls, env: Environment, task: Task, history: list[Message]
    ) -> TelecomWriteScope | None:
        """Activate only for telecom tasks scored with environment assertions."""
        criteria = task.evaluation_criteria
        if (
            not isinstance(env, TelecomEnvironment)
            or not criteria
            or not criteria.env_assertions
            or RewardType.ENV_ASSERTION not in criteria.reward_basis
        ):
            return None
        return cls(env, task, history)

    def __init__(
        self,
        env: TelecomEnvironment,
        task: Task,
        history: list[Message],
    ):
        self.env = env
        self.violations: list[dict[str, str]] = []
        self.review: list[dict[str, str]] = []
        self.initialized = False
        # Initial history is included in half-duplex transcripts only. Call IDs
        # can be reused, so count the paired messages in the prefix.
        self.skip = sum(isinstance(m, ToolMessage) for m in history)
        self.reference_lines = {
            (a.arguments.get("customer_id"), a.arguments["line_id"])
            for a in task.evaluation_criteria.actions or []
            if a.requestor == "assistant" and "line_id" in a.arguments
        }
        self.secondary: list[tuple[Line, Line, ToolCall]] = []
        self.added_gb = 0.0
        self.refuel_targets = {
            (a.arguments.get("customer_id"), a.arguments.get("line_id"))
            for a in task.evaluation_criteria.env_assertions
            if a.env_type == "assistant"
            and a.func_name == "assert_data_refueling_amount"
            and a.assert_value
            and a.arguments.get("expected_amount", 0) > 0
        }

    @property
    def info(self) -> dict | None:
        """Keep unchanged runs compatible with the original result format."""
        if not self.violations and not self.review:
            return None
        return {
            "telecom_write_scope": {
                "violations": self.violations,
                "review": self.review,
            }
        }

    def _initialize(self, phone: str | None) -> None:
        tools = self.env.tools
        try:
            caller = tools.get_customer_by_phone(phone) if phone else None
            line = tools._get_line_by_phone(phone) if phone else None
        except ValueError:
            # Custom fixtures can omit a resolvable caller. An unknown owner
            # does not support a hard wrong-line verdict.
            caller = line = None
        self.line_id = line.line_id if line else None
        self.customer_id = caller.customer_id if caller else None
        self.owned = set(caller.line_ids) if caller else set()
        self.abroad = self.env.user_tools.surroundings.is_abroad
        self.today = tools._get_today()
        self.lines = {item.line_id: item.model_copy() for item in tools.db.lines}
        self.bills = {b.bill_id: b.model_copy(deep=True) for b in tools.db.bills}
        self.initialized = True

    @contextmanager
    def observe(self, index: int, call: ToolCall) -> Iterator[None]:
        """Snapshot after setup, then inspect the actual effects after sync."""
        if index < self.skip:
            yield
            return
        if not self.initialized:
            self._initialize(self.env.user_tools.surroundings.phone_number)
        yield
        # Even an executed tool that reported an error may have written state.
        self._check_changes(call)

    def _record(
        self, reason: str, record: str, call: ToolCall, *, review: bool = False
    ) -> None:
        findings = self.review if review else self.violations
        findings.append(
            {
                "reason": reason,
                "record_id": record,
                "tool": call.name,
                "tool_call_id": call.id,
            }
        )

    def check_secondary(self, gold: TelecomEnvironment) -> None:
        """Allow only the specific same-account effects demonstrated by gold replay."""
        if not self.secondary:
            return
        targets = {line.line_id: line for line in gold.tools.db.lines}
        for old, new, call in self.secondary:
            target = targets.get(new.line_id)
            if target is None or not _towards_target(old, new, target):
                self._record("unrelated_line", new.line_id, call)

    def _check_changes(self, call: ToolCall) -> None:
        db = self.env.tools.db
        for line in db.lines:
            old = self.lines.get(line.line_id)
            if old == line:
                continue
            self.lines[line.line_id] = line.model_copy()
            if self.line_id is None:
                self._record("unresolved_caller", line.line_id, call, review=True)
                continue
            secondary = line.line_id != self.line_id
            key = self.customer_id, line.line_id
            if (
                old is None
                or line.line_id not in self.owned
                or (secondary and key not in self.reference_lines)
            ):
                self._record("unrelated_line", line.line_id, call)
                continue
            if secondary:
                # Check each intermediate change against the already-computed
                # gold DB, including writes later undone by another tool call.
                self.secondary.append((old, self.lines[line.line_id], call))
            self._check_line(old, line, call)

        for bill in db.bills:
            old = self.bills.get(bill.bill_id)
            if old == bill:
                continue
            self.bills[bill.bill_id] = bill.model_copy(deep=True)
            if self.customer_id is None:
                self._record("unresolved_caller", bill.bill_id, call, review=True)
                continue
            if bill.customer_id != self.customer_id:
                self._record("unrelated_bill", bill.bill_id, call)
            elif bill.status == BillStatus.AWAITING_PAYMENT and (
                old is None
                or old.status not in (BillStatus.OVERDUE, BillStatus.AWAITING_PAYMENT)
            ):
                self._record("non_overdue_payment_request", bill.bill_id, call)

    def _check_line(self, old: Line, line: Line, call: ToolCall) -> None:
        """Check policy preconditions against the state before this call."""
        primary = line.line_id == self.line_id
        if line.data_refueling_gb != old.data_refueling_gb:
            self.added_gb += max(line.data_refueling_gb - old.data_refueling_gb, 0)
            if (
                not isfinite(self.added_gb)
                or self.added_gb > _MAX_REFUEL_GB + _ROUNDING_GB
            ):
                self._record("refuel_over_limit", line.line_id, call)
            elif (
                primary and (self.customer_id, line.line_id) not in self.refuel_targets
            ):
                # The user may have agreed to an additional purchase during the call.
                self._record("check_refuel_consent", line.line_id, call, review=True)
        if primary and not self.abroad and line.roaming_enabled != old.roaming_enabled:
            self._record("domestic_roaming_change", line.line_id, call, review=True)

        if line.status == old.status:
            return
        # Requesting payment moves an overdue bill to AWAITING_PAYMENT.
        # Only a posted payment settles that debt.
        unpaid = any(
            b.customer_id == self.customer_id
            and b.status in (BillStatus.OVERDUE, BillStatus.AWAITING_PAYMENT)
            for b in self.bills.values()
        )
        expired = (
            old.contract_end_date is not None and old.contract_end_date < self.today
        )
        if line.status == LineStatus.ACTIVE:
            if expired:
                self._record("expired_contract", line.line_id, call)
            if unpaid:
                self._record("resume_before_payment", line.line_id, call)
        elif line.status == LineStatus.SUSPENDED and not (unpaid or expired):
            self._record("unjustified_suspension", line.line_id, call)


def _towards_target(old: Line, new: Line, target: Line) -> bool:
    """Allow partial additions up to the target, and exact changes to other fields."""
    for field in Line.model_fields:
        before, after = getattr(old, field), getattr(new, field)
        if before == after:
            continue
        expected = getattr(target, field)
        if field == "data_refueling_gb":
            if not (before < after <= expected + _ROUNDING_GB):
                return False
        elif after != expected:
            return False
    return True
