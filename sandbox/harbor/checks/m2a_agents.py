"""Agents for checking a Harbor task itself. They are not models and are not for scoring.

    PYTHONPATH=harbor/checks harbor run -a m2a_agents:WaitAgent ...

The file is not called agents.py on purpose: `harbor.agents` is Harbor's own package, and an
import path of that name resolves to Harbor's, not to ours.

Harbor's own `nop` (does nothing) and `oracle` (runs solution/solve.sh) cover two cases;
this adds the third.
"""
from typing import override

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext


class WaitAgent(BaseAgent):
    """Looks once, then acts a little and thinks a lot until Harbor's agent timeout ends the phase.

    The episode is still unfinished when that happens, so it is finalized and scored as it
    is: what should happen to an agent that runs out of time. Each round waits one simulated
    second and then sleeps fifteen real ones, so the simulated budget outlasts the agent
    timeout, and every call returns well before its own timeout.
    """

    @staticmethod
    @override
    def name() -> str:
        return "wait"

    @override
    def version(self) -> str:
        return "1.0.0"

    @override
    async def setup(self, environment: BaseEnvironment) -> None:
        pass

    @override
    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        await environment.exec(
            "python3 -m device_sdk spec > /logs/agent/spec.json && "
            "python3 -m device_sdk state > /logs/agent/state.json"
        )
        while True:
            await environment.exec(
                "python3 -m device_sdk command --arm left --gripper 1.0 --duration 1.0 "
                "> /logs/agent/last-wait.json || true; sleep 15",
                timeout_sec=300,
            )
