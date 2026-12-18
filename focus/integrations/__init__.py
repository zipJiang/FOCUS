"""Adapters to training frameworks. The engine ends at data; these hand it over.

Every integration asks the user for the same thing -- a
:data:`~focus.integrations.common.CollectorFor` that builds the collector for one
:class:`~focus.integrations.common.Problem` under the trainer's current policy -- and
sends critic records to a :data:`~focus.integrations.common.CriticSink`.
:mod:`focus.integrations.tinker` supplies a training loop you run;
:mod:`focus.integrations.slime` supplies the rollout step and hooks Slime calls, under
which Slime trains on the FOCUS advantages exactly, and a driver for Slime's own loop
(synchronous or 1-step async) that hosts a served critic
(:mod:`focus.services.critic`) on GPUs of its own, on the actor's, or elsewhere. A
rollout drives that critic step by step through the
:class:`~focus.integrations.common.StepCritic` protocol.
:mod:`focus.integrations.warmup` trains it before the actor does.
"""

from focus.integrations.common import (
    CollectorFor,
    CriticSink,
    JsonlDirectory,
    Problem,
    StepCritic,
    collect_records,
)

__all__ = [
    "Problem",
    "CollectorFor",
    "CriticSink",
    "JsonlDirectory",
    "StepCritic",
    "collect_records",
]
