"""Train with Slime on FOCUS collections, with Slime training on FOCUS's advantages.

Slime owns the loop; FOCUS runs each rollout step and supplies the hooks that make
Slime's policy gradient use the FOCUS advantages exactly (see
:mod:`focus.integrations.slime.hooks` for the resulting objective). A task module
builds two functions from the user's
:data:`~focus.integrations.common.CollectorFor`:

.. code-block:: python

    generate_rollout = make_rollout(collector_for, critic_sink=JsonlDirectory(path))
    evaluate = make_evaluate(collector_for)

and Slime is launched with the flags ``python -m focus.integrations.slime flags``
prints for those paths. Every setting that would alter an advantage is refused when
the rollout starts (on the actor's own args, role overrides applied) and again on
every training step.

The pieces, each usable on its own:

* :mod:`~focus.integrations.slime.hooks` and the contract keep Slime's policy
  gradient on the FOCUS advantages exactly;
* :mod:`~focus.integrations.slime.rollout` turns FOCUS collections into Slime
  rollouts (one search tree per prompt) and steps the served critic;
* :mod:`~focus.integrations.slime.critic` hosts the critic -- on GPUs of its own (one
  or many nodes), on the actor's, or as an external server -- and
  :class:`~focus.integrations.slime.critic.SlimeCritic` reaches it from the rollout;
* :mod:`~focus.integrations.slime.driver` is Slime's training loop, synchronous or
  1-step async, with the critic's part (``python -m focus.integrations.slime train``).

:mod:`focus.integrations.warmup` trains the critic before the first step.

Verified against Slime ``3edd3682`` (2026-09-08) and its pinned Megatron-LM
``1dcf0daf``.
"""

from focus.integrations.slime._contract import (
    check_rollout_args,
    check_train_args,
    required_flags,
)
from focus.integrations.slime.critic import SlimeCritic
from focus.integrations.slime.hooks import (
    advantages,
    preserve_advantages,
    sum_policy_tokens,
)
from focus.integrations.slime.rollout import (
    GenerateHook,
    RolloutFn,
    make_evaluate,
    make_rollout,
)
from focus.integrations.slime.samples import to_sample

__all__ = [
    "GenerateHook",
    "RolloutFn",
    "SlimeCritic",
    "advantages",
    "check_rollout_args",
    "check_train_args",
    "make_evaluate",
    "make_rollout",
    "preserve_advantages",
    "required_flags",
    "sum_policy_tokens",
    "to_sample",
]
