"""ActionPort: the only thing between the API and the official run_episode loop.

run_episode asks for one action at a time; the API delivers actions when the
agent sends them. This queue joins the two. It knows nothing about prompts,
models, tasks, scene truth or scores, and only ever sees 14D joint actions.
"""
from collections import deque
import threading
import time

from mind2act_eval.contracts import Action, PolicyStop

TICKS_PER_ROW = 4


def action_from_row(row):
    return Action(tuple(row[0:6]), tuple(row[7:13]), row[6], row[13])


def hold_rows(target, ticks):
    """Hold one target for an exact number of physics ticks."""
    return [(target, min(TICKS_PER_ROW, ticks - start)) for start in range(0, ticks, TICKS_PER_ROW)]


class ActionPort:
    """One episode's action queue, shared between run_episode and the API thread.

    reset, act, peek_next_action, action_physics_ticks and confirm_action_executed are called by
    run_episode and lock ``cv`` themselves; touch, submit and wait_parked are called by the API
    thread with ``cv`` held. ``waiting`` is True while run_episode is parked on a fresh observation.
    ``padded_idle_step`` is True once _stop has held still for one row before ending the episode.
    """

    score_at_stop = True

    def __init__(self, *, stop_requested=lambda: False, idle_s=1800., wall_s=21600., clock=time.monotonic):
        self.cv = threading.Condition()
        self._stop_requested, self._idle_s, self._wall_s, self._clock = stop_requested, idle_s, wall_s, clock
        self._rows = deque()
        self._pending = None
        self.observation = None
        self.waiting = False
        self.ended = False
        self.padded_idle_step = False
        self.executed_ticks = 0
        self.last_target = None
        self.stop_detail = self._failure = None
        self._touched = self._started = None
        self._decision_budget = None

    def bind_decision_budget(self, budget):
        """Store the official run_episode DecisionBudget handle."""
        self._decision_budget = budget

    def touch(self):
        self._touched = self._clock()

    def submit(self, rows):
        if not self.waiting or not rows:
            raise RuntimeError("not ready for actions")
        self._rows.extend(rows)
        self.waiting = False
        self.cv.notify_all()

    def wait_parked(self):
        while not (self.waiting or self.ended):
            self.cv.wait()

    def fail(self, detail):
        """Infrastructure broke: end the episode as invalid, not as a score."""
        with self.cv:
            self._failure = detail
            self.waiting = False
            self.cv.notify_all()

    def reset(self, seed):
        self._started = self._clock()

    def validate_clock(self, clock):
        if (clock.physics_hz, clock.control_hz) != (120, 30):
            raise ValueError("server requires 120 Hz physics and 30 Hz control")

    @property
    def requires_rgb(self):
        return not self._rows

    def _stop(self, detail):
        """End the episode for ``detail``.

        The official scorers need a sample taken after physics (PR5 wants tick >= 1), so an
        episode stopped before any action first holds still for one row: doing nothing is then
        scored as the state it is in instead of failing as invalid. The request to stop stays in
        force, so the next act() stops for good. The outcome then carries ``padded_idle_step``.
        """
        if self.executed_ticks == 0 and self.observation is not None:
            self.padded_idle_step = True
            self._rows.clear()
            held = self.observation
            self._rows.append((Action(held.left_arm, held.right_arm, held.left_gripper, held.right_gripper),
                               TICKS_PER_ROW))
            self.waiting = False
            self.cv.notify_all()
            return
        self.waiting = False
        self.stop_detail = detail
        self._rows.clear()
        raise PolicyStop("done", detail)

    def _check(self):
        if self._failure is not None:
            raise RuntimeError(self._failure)
        if self._stop_requested():
            self._stop("finalize")

    def act(self, observation):
        """Return the next action row, parking until the API delivers one.

        The wall limit counts from reset; the idle limit counts from the first request.
        """
        with self.cv:
            if self._pending is not None:
                raise RuntimeError("previous row was not confirmed")
            self._check()
            if not self._rows:
                self.observation = observation
                self.waiting = True
                self.cv.notify_all()
                parked = self._clock()
                while not self._rows:
                    now = self._clock()
                    self._check()
                    if now - self._started >= self._wall_s:
                        self._stop("wall_limit")
                    if self._touched is not None and now - max(parked, self._touched) >= self._idle_s:
                        self._stop("idle_limit")
                    self.cv.wait(0.2)
            self._pending = self._rows.popleft()
            self.last_target = self._pending[0]
            return self._pending[0]

    def peek_next_action(self):
        with self.cv:
            return self._rows[0][0] if self._rows else None

    @property
    def action_physics_ticks(self):
        return self._pending[1]

    def confirm_action_executed(self, ticks):
        with self.cv:
            self._pending = None
            self.executed_ticks += ticks

    def result_metadata(self):
        return {"bridge_protocol": "mind2act-server-v1", "stop_detail": self.stop_detail}

    def close(self):
        with self.cv:
            self.waiting = False
            self.ended = True
            self.cv.notify_all()
