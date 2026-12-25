"""One step = one checked action in, one observation out."""
import base64
from collections import OrderedDict
import hashlib
import io
import json

from . import PROTOCOL, agent_text
from .motion import Refused
from .port import action_from_row, hold_rows, TICKS_PER_ROW
from mind2act_eval.contracts import Action

KEEP_REPLIES = 16


class Conflict(Exception):
    """Well-formed but not possible right now."""

    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def encode_image(image):
    from PIL import Image
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=95)
    return {"mime": "image/jpeg", "base64": base64.b64encode(buffer.getvalue()).decode("ascii")}


class Service:
    """The API's side of one episode, called from the HTTP handler threads.

    ``_seen`` maps every request id ever used to the fingerprint of its action, so an id reused for
    a different action is refused; ``_replies`` keeps the last KEEP_REPLIES full replies, so
    resending an id returns the same reply.
    """

    def __init__(self, port, rules, *, planner, public, physics_ticks, journal=None, log=lambda text: None):
        self.port, self.rules, self.planner = port, rules, planner
        self.public, self.physics_ticks = public, physics_ticks
        self.journal, self.log = journal or (lambda kind, data: None), log
        self._replies = OrderedDict()
        self._seen = {}
        self._running = None
        self._last = None
        self._images = (None, None)

    def _encoded_images(self, observation):
        if self._images[0] is not observation:
            self._images = (observation, {name: encode_image(image) for name, image in observation.rgb.items()})
        return self._images[1]

    def _reply(self, request_id, ok, message, executed):
        """The reply to a request; after the episode has ended, with the last observation before the end."""
        obs = self.port.observation
        remaining = max(0, self.physics_ticks - self.port.executed_ticks)
        reply = {
            "protocol": PROTOCOL, "request_id": request_id, "ok": ok, "message": message,
            "executed_ticks": executed, "tick": self.port.executed_ticks,
            "remaining_ticks": remaining, "remaining_s": round(remaining / 120, 4),
            "done": self.port.ended, "last_action": self._last,
            "observation": {
                "tick": obs.tick, "instruction": obs.instruction,
                "left_arm_rad": list(obs.left_arm), "left_gripper": obs.left_gripper,
                "right_arm_rad": list(obs.right_arm), "right_gripper": obs.right_gripper,
                "grasp_point": self.planner.state(obs) if self.planner else None,
                "images": self._encoded_images(obs),
            },
        }
        return reply

    def _rows(self, action, obs, last):
        """Compile a checked action to rows. Raises Refused."""
        if action["type"] == "joints":
            return [(action_from_row(row), TICKS_PER_ROW) for row in action["rows"]], "Executed."
        if action["type"] == "wait":
            target = last or Action(obs.left_arm, obs.right_arm, obs.left_gripper, obs.right_gripper)
            return hold_rows(target, action["ticks"]), "Held the current targets."
        actions, message = self.planner.plan(action["targets"], obs, last)
        if not actions:
            raise Refused("The planner returned no motion.")
        return [(item, TICKS_PER_ROW) for item in actions], message

    def ready(self):
        with self.port.cv:
            return self.port.observation is not None

    def spec(self):
        texts = getattr(self.planner, "texts", None) or {}
        with self.port.cv:
            obs = self.port.observation
            if obs is None:
                raise Conflict("starting", "simulator is still starting")
            self.port.touch()
            return {
                "protocol": PROTOCOL, "instruction": obs.instruction, **self.public,
                "task_recipe": agent_text.recipe(self.public.get("task_id"), self.public.get("difficulty")),
                "robot_manual": texts.get("robot_manual"),
                "actions": self.rules.describe(texts),
                "step_request": {"request_id": "<unique per action; resend the same id to get the same reply>",
                                 "action": "<one of actions, or null to only observe>"},
                "observation": {"cameras": sorted(obs.rgb), "arm_unit": "rad",
                                "gripper": "0 closed, 1 open. Closed on nothing it reads about 0.185, and higher "
                                           "while holding an object; 0 is never reached"},
                "clock": {"physics_hz": 120, "control_hz": 30, "simulation": "paused between steps"},
                "budget": {"physics_ticks": self.physics_ticks, "simulated_s": self.physics_ticks / 120},
                "notes": ["One action at a time.", "There is no reset.",
                          "done=true means the episode is over; no score is returned.",
                          "The tools are shell commands: wait_steps is `m2a wait <ticks>`, move_eef is "
                          "`m2a move_eef '{<dimension>: <number>, ...}'`."],
            }

    def step(self, body):
        """Carry out one checked request and return its reply.

        A request without an action only observes: that is free and leaves no record. From the
        moment an id is seen it counts as used, whatever happens to the connection. Planning may
        be slow, so it runs without the port's lock; the simulation stays parked meanwhile. A
        planner that raises is not the agent's fault: the episode becomes invalid instead of
        getting a low score. When the planner has an ``arrival`` check, its verdict joins the message.
        """
        request_id, action = self.rules.check_step(body)
        fingerprint = hashlib.sha256(json.dumps(action, sort_keys=True).encode()).hexdigest()
        with self.port.cv:
            if self.port.observation is None:
                raise Conflict("starting", "simulator is still starting")
            self.port.touch()
            if request_id in self._seen:
                if self._seen[request_id] != fingerprint:
                    raise Conflict("id_reused", "request_id was already used for a different action")
                if self._running == request_id:
                    raise Conflict("in_progress", "this action is still running; resend the same request later")
                if request_id in self._replies:
                    return self._replies[request_id]
                raise Conflict("expired", "this action already ran; its reply is no longer kept")
            if self._running is not None:
                raise Conflict("busy", "another action is running")
            if action is None:
                self.port.wait_parked()
                return self._reply(request_id, True, "", 0)
            if self.port.ended or not self.port.waiting:
                if not self.port.ended:
                    raise Conflict("busy", "simulator is not ready for an action")
                return self._reply(request_id, False, "The episode has ended.", 0)
            self._seen[request_id], self._running = fingerprint, request_id
            self.journal("requested", {"request_id": request_id, "action": action})
            before, observation, last = self.port.executed_ticks, self.port.observation, self.port.last_target
        rows, ok = None, True
        try:
            rows, message = self._rows(action, observation, last)
        except Refused as refused:
            ok, message = False, str(refused)
        except Exception as error:
            self.log(f"planner failure: {type(error).__name__}: {error}")
            ok, message = False, "Internal failure; the episode has ended."
            self.port.fail("planner failure")
        with self.port.cv:
            try:
                if rows is not None:
                    if self.port.ended or not self.port.waiting:
                        self.port.wait_parked()
                        ok, message = False, "The episode has ended."
                    else:
                        self.port.submit(rows)
                self.port.wait_parked()
                executed = self.port.executed_ticks - before
                arrival = getattr(self.planner, "arrival", None)
                if rows is not None and arrival is not None:
                    message = " ".join(part for part in (message, arrival(self.port.observation)) if part)
                self._last = {"request_id": request_id, "type": action["type"], "ok": ok,
                              "message": message, "executed_ticks": executed}
                reply = self._reply(request_id, ok, message, executed)
                self.journal("completed", {**self._last, "tick": reply["tick"], "done": reply["done"]})
                self._replies[request_id] = reply
                while len(self._replies) > KEEP_REPLIES:
                    self._replies.popitem(last=False)
                return reply
            finally:
                self._running = None
                self.port.touch()
