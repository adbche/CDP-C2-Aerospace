"""Transport-independent contracts shared by simulation gateway adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from command_agent.domain import Action, Event, Observation, Receipt

ClockMode = Literal["lockstep_event", "lockstep_frame", "realtime", "offline_fake"]


@dataclass(frozen=True)
class GatewayCapabilities:
    """Declarative transport and clock semantics exposed by a gateway backend."""

    backend_id: str
    clock_mode: ClockMode
    deterministic_step: bool
    max_platforms_supported: int | None = None
    supports_late_receipts: bool = False
    supports_pub_telemetry: bool = False


@runtime_checkable
class ReactGateway(Protocol):
    """The operations required by the loop, including lightweight test doubles."""

    def observe(self) -> Observation: ...
    def submit(self, action: Action) -> Receipt: ...
    def advance(self, seconds: int) -> tuple[Event, ...]: ...
    def is_terminal(self) -> bool: ...


@runtime_checkable
class GatewayProtocol(ReactGateway, Protocol):
    """A managed gateway; its owner closes it after the experiment."""

    def close(self) -> None: ...


@runtime_checkable
class ReceiptUpdatesGateway(Protocol):
    """Optional capability for receipts resolved while the simulation advances."""

    def pop_receipt_updates(self) -> list[Receipt]: ...


@runtime_checkable
class ScenarioAdapter(Protocol):
    """Domain adapter decoupling tactical planners from scenario-specific primitives."""

    scenario_family: str

    def build_observation(self, raw_obs: Observation, domain_state: dict[str, Any] | None) -> Observation: ...
    def domain_precheck(self, plan: Any, situation: Any) -> tuple[bool, str]: ...
