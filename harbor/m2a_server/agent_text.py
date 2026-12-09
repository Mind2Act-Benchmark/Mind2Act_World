"""What the agent is told besides the formats: Mind2Act's own texts, rendered for this episode.

The official agent input (mind2act_eval.adapters.agent_input) renders a robot manual for a station
(table height, arm mounts), tool descriptions for the move_eef bounds, and one recipe with its
scoring table per task and difficulty. This module calls those same functions from the installed
official package, so a new task, a new station or a new official release needs no copy here.

The official agent also has memory_resolve, give_up and a limit of 150 model calls, which this
server does not have. OMITTED lists the only two sentences of the manual changed for that. If the
official wording no longer contains one of them, render() refuses, so a release that rewrites the
manual is noticed instead of reaching the agent half edited.
"""
import re
from types import SimpleNamespace

from . import eef_pose

OMITTED = (
    ("Other tools are wait_steps, memory_resolve, and give_up; follow their definitions.",
     "The other tool is wait_steps; follow its definition."),
    ("Two budgets run down at once and whichever empties first ends the episode: 150 LLM calls and the "
     "environment's own step limit,",
     "One budget runs down as the episode goes: the environment's own step limit,"),
)
OFFICIAL_TOOLS = ("move_eef", "give_up", "wait_steps", "memory_resolve")


def recipe(task_id, difficulty):
    """The official recipe with its scoring table for this task and difficulty; None when there is none."""
    from mind2act_eval.adapters.agent_input.recipes import RECIPES
    text = RECIPES.get(task_id, {}).get(difficulty)
    return text.rstrip() if isinstance(text, str) else None


def _replace_once(text, old, new):
    pattern = r"\s+".join(re.escape(word) for word in old.split())
    result, count = re.subn(pattern, lambda match: new, text)
    if count != 1:
        raise ValueError(f"the official robot manual has {count} copies of {old[:50]!r}; check agent_text.OMITTED "
                         "against this release")
    return result


def render(bounds, max_duration_s, mounts, table_height, *, wait_ticks=(1, 1200)):
    """Robot manual and the move_eef and wait_steps descriptions for this station.

    bounds are the move_eef bounds published to the agent, mounts the arms' world poses
    ([x, y, z, qw, qx, qy, qz] per arm) and table_height the table top, all as the planner uses
    them. Returns {"robot_manual", "move_eef", "wait"}. Refuses when the official profile's wait
    range differs from this server's.
    """
    from mind2act_eval.adapters.agent_input import policy, templates
    station = SimpleNamespace(
        _axis_bounds=lambda label: list(bounds[label]), _max_duration_s=float(max_duration_s),
        _tools=[{"function": {"name": name, "parameters": {"properties": {"targets": {}}}}} for name in OFFICIAL_TOOLS])
    profile = policy.build_profile(station, {"table_surface_z_m": float(table_height),
                                             "mounts": {arm: [float(v) for v in mounts[arm]] for arm in ("left", "right")}},
                                   eef_pose)
    interface = profile["tool_interface"]
    if (interface["wait_min_ticks"], interface["wait_max_ticks"]) != tuple(wait_ticks):
        raise ValueError(f"the official wait range is {interface['wait_min_ticks']}..{interface['wait_max_ticks']}, "
                         f"this server's is {wait_ticks[0]}..{wait_ticks[1]}")
    manual = templates.render_system(profile)
    for old, new in OMITTED:
        manual = _replace_once(manual, old, new)
    tools = {tool["function"]["name"]: tool["function"]["description"]
             for tool in templates.render_tools(station, profile)}
    return {"robot_manual": manual, "move_eef": tools["move_eef"], "wait": tools["wait_steps"]}
