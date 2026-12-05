"""Is there food on the fork? The bite loop's one call site for it (engine.Feeding._feed): after an approach stopped on
contact near the mouth (a bite taken early), after a presentation refused, and after no bite was felt in time -- the
arm back over the bowl (the retract done). Nothing in the engine senses food on the fork today (force.py: a piece is
far under the observer's noise), so this answers None (not known) and the engine does as before.

    food_on_fork(robot, arm, after) -> True | False | None
        after   "early_bite" | "presentation_refused" | "no_bite": what just ended
        True    food seen on the fork: not a bite; the next Feed presents it again
        False   none on it: early_bite / no_bite counted as a bite taken; presentation_refused: the next Feed picks a
                new piece
        None    the check off (food_check.use, default false), or unsure: as before (early_bite counted;
                presentation_refused: the user asked, Try again / New bite; no_bite: presented again)

A check (the wrist camera's image of the tines, say) replaces the body of food_on_fork; it must never raise for a
reason of its own (an exception is logged and taken as None) and must not move the arm.
"""

from __future__ import annotations

import logging

from rammp_feeding.config import cfg

log = logging.getLogger("rammp")


def on() -> bool:
    """food_check.use (default false): the check runs at all."""
    return bool(cfg.get("food_check.use", False))


def food_on_fork(robot, arm, after: str) -> bool | None:
    """Whether food is on the fork now (see the module's doc). Today: None (no check)."""
    return None
