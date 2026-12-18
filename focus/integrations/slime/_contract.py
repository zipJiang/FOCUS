"""The Slime settings under which a FOCUS advantage reaches the gradient unchanged.

FOCUS computes every advantage; Slime must train on exactly that number. Slime has
many switches that would rescale, center, whiten, reweight or mask it somewhere
between the rollout and the optimizer, and several are on by default or look
harmless. One table of rules names each requirement once: it is checked on the
rollout's args and on the actor's own args (Megatron role overrides applied, as
Slime builds them), and the rules that a flag satisfies print those flags.

Verified against Slime ``3edd3682`` (2026-09-08) with Megatron-LM ``1dcf0daf``
(Slime's pinned Megatron, plus ``docker/patch/latest/megatron.patch``, which does
not touch loss or gradient scaling). Line references are to those revisions.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

#: The hooks Slime must load, by the dotted paths ``load_function`` resolves.
REWARD_POST_PROCESS = "focus.integrations.slime.preserve_advantages"
ADVANTAGE_FUNCTION = "focus.integrations.slime.advantages"
PG_LOSS_REDUCER = "focus.integrations.slime.sum_policy_tokens"


def _setting(args: Any, name: str) -> Any:
    """Read a Slime argument, refusing a Slime that no longer defines it.

    A renamed flag must stop the run rather than read as its safe default: the
    check would then pass while the renamed switch rewrites the advantage.
    """
    if not hasattr(args, name):
        raise ValueError(
            f"Slime args have no {name!r}; this Slime differs from the revision the "
            + "FOCUS integration was verified against (3edd3682). Re-verify the "
            + "advantage path before training."
        )
    return getattr(args, name)


@dataclass(frozen=True)
class _Rule:
    """One requirement on one Slime argument, and the flags that meet it, if any."""

    setting: str
    ok: Callable[[Any], bool]
    reason: str
    flags: tuple[str, ...] = ()


def _is(value: Any) -> Callable[[Any], bool]:
    return lambda v: v == value


def _off(value: Any) -> bool:
    return not value


def _unset(value: Any) -> bool:
    return value is None


#: Checked on the actor's args, which are what Slime trains with.
_TRAIN_RULES = (
    _Rule(
        "advantage_estimator",
        _is("grpo"),
        "the estimator is replaced by the FOCUS hook, but 'gspo' and 'cispo' change "
        + "the policy loss (loss.py:1020, 1034) and 'ppo' enables Slime's critic",
        ("--advantage-estimator", "grpo"),
    ),
    _Rule(
        "custom_advantage_function_path",
        _is(ADVANTAGE_FUNCTION),
        "the FOCUS hook broadcasts each sample's FOCUS weight over its tokens",
        ("--custom-advantage-function-path", ADVANTAGE_FUNCTION),
    ),
    _Rule(
        "custom_pg_loss_reducer_function_path",
        _is(PG_LOSS_REDUCER),
        "Slime's default reducer averages each rollout's tokens (cp_utils.py:73), "
        + "so a segment's weight would shrink with the size of its tree",
        ("--custom-pg-loss-reducer-function-path", PG_LOSS_REDUCER),
    ),
    _Rule(
        "normalize_advantages",
        _off,
        "--normalize-advantages whitens advantages across the step after the custom "
        + "hook runs (loss.py:818)",
    ),
    _Rule(
        "use_opd",
        _off,
        "on-policy distillation adds a teacher KL term to the advantages after the "
        + "custom hook runs (loss.py:809)",
    ),
    _Rule(
        "kl_coef",
        _is(0),
        "--kl-coef shapes rewards only in Slime's own estimators; the FOCUS hook "
        + "ignores it, so a nonzero value would silently do nothing",
    ),
    _Rule(
        "use_kl_loss",
        _off,
        "--use-kl-loss adds a KL term to the policy loss (loss.py:1115)",
    ),
    _Rule(
        "entropy_coef",
        _is(0),
        "--entropy-coef adds an entropy bonus to the policy loss (loss.py:1113)",
    ),
    _Rule(
        "use_tis",
        _off,
        "--use-tis multiplies each token's loss by a truncated importance weight",
    ),
    _Rule(
        "get_mismatch_metrics",
        _off,
        "--get-mismatch-metrics is not metrics-only: it runs the TIS function, which "
        + "multiplies each token's loss by its importance weight (loss.py:1049, 903)",
    ),
    _Rule(
        "custom_tis_function_path",
        _unset,
        "a custom TIS function reweights or masks token losses",
    ),
    _Rule("use_opsm", _off, "--use-opsm masks token losses by sequence-level KL"),
    _Rule(
        "eps_clip_c",
        _unset,
        "dual-clip PPO (--eps-clip-c) caps the loss of negative-advantage tokens",
    ),
    _Rule(
        "calculate_per_token_loss",
        _off,
        "--calculate-per-token-loss divides the step's loss by its token count",
    ),
    _Rule(
        "context_parallel_size",
        _is(1),
        "the token-sum reducer needs unsplit response tokens",
    ),
    _Rule(
        "loss_type",
        _is("policy_loss"),
        "only Slime's policy loss carries the FOCUS advantage",
    ),
    _Rule(
        "rollout_data_postprocess_path",
        _unset,
        "a rollout-data post-process hook runs after the advantages are set and may "
        + "rewrite them (actor.py:473)",
    ),
)

#: Checked on the rollout's (base) args.
_ROLLOUT_RULES = (
    _Rule(
        "custom_reward_post_process_path",
        _is(REWARD_POST_PROCESS),
        "Slime's default centers rewards within each prompt group (rollout.py:295)",
        ("--custom-reward-post-process-path", REWARD_POST_PROCESS),
    ),
    _Rule(
        "n_samples_per_prompt",
        _is(1),
        "FOCUS branches inside each tree",
        ("--n-samples-per-prompt", "1"),
    ),
    _Rule(
        "use_dynamic_batch_size",
        bool,
        "trees emit a variable number of samples, which the static micro-batch "
        + "path rejects (dp_schedule.py:178); set --max-tokens-per-gpu with it",
        ("--use-dynamic-batch-size",),
    ),
    _Rule(
        "rollout_global_dataset",
        bool,
        "the FOCUS rollout draws prompts from Slime's global dataset",
    ),
    _Rule(
        "custom_convert_samples_to_train_data_path",
        _unset,
        "a custom sample conversion bypasses the reward post-process hook",
    ),
    _Rule("reward_key", _unset, "FOCUS writes a scalar reward"),
    _Rule(
        "partial_rollout", _off, "--partial-rollout resumes samples, not search trees"
    ),
    _Rule(
        "dynamic_sampling_filter_path",
        _unset,
        "dynamic sampling filters are not applied by the FOCUS rollout",
    ),
)


def _problems(rules: tuple[_Rule, ...], args: Any) -> list[str]:
    return [
        f"{rule.setting}={_setting(args, rule.setting)!r}: {rule.reason}"
        + (f" (use {' '.join(rule.flags)})" if rule.flags else "")
        for rule in rules
        if not rule.ok(_setting(args, rule.setting))
    ]


def _refuse(problems: list[str]) -> None:
    if problems:
        raise ValueError(
            "Slime would not train on the FOCUS advantages as given:\n  "
            + "\n  ".join(problems)
        )


def check_train_args(args: Any) -> None:
    """Refuse any training setting that would change a FOCUS advantage.

    ``args`` are the actor's own (see :func:`actor_args`). Names every offending
    setting at once.
    """
    _refuse(_problems(_TRAIN_RULES, args))


def actor_args(args: Any) -> Any:
    """The args Slime trains the actor with: ``args`` with the actor's Megatron role
    overrides applied, exactly as Slime builds them (``placement_group.py:168``)."""
    path = _setting(args, "megatron_config_path")
    if path is None:
        return args
    from slime.utils.arguments import parse_megatron_role_args

    return parse_megatron_role_args(args, path, role="actor")


def check_rollout_args(args: Any) -> Any:
    """Refuse a configuration that would drop trees or change an advantage.

    Checks the rollout rules on ``args`` and the training rules on the actor's own
    args, which it returns.
    """
    actor = actor_args(args)
    problems = _problems(_ROLLOUT_RULES, args)
    batch = _setting(args, "rollout_batch_size")
    step = _setting(args, "global_batch_size")
    if not step or batch % step:
        problems.append(
            f"--rollout-batch-size ({batch}) must be a multiple of --global-batch-size "
            + f"({step}): trailing trees that do not fill a step are dropped silently "
            + "(dp_schedule.py:135)"
        )
    if _setting(args, "over_sampling_batch_size") not in (None, batch):
        problems.append("--over-sampling-batch-size is not used by the FOCUS rollout")
    _refuse(problems + _problems(_TRAIN_RULES, actor))
    return actor


def samples_per_step_multiple(actor: Any) -> int:
    """What each optimizer step's sample count must be a multiple of.

    Slime packs a step's samples into micro-batches, rounds their count up to a
    multiple of the actor's data-parallel size, and can only split bins holding
    several samples (``dp_schedule.py:125, 168-178``). A step whose samples each fill
    a micro-batch -- long agent transcripts -- therefore needs a sample count
    divisible by that size, or Slime asserts. This is the size the actor publishes as
    ``train_parallel_config["dp_size"]`` (``actor.py:106``); ``actor`` are its args.
    """
    if (_setting(actor, "virtual_pipeline_model_parallel_size") or 1) > 1:
        raise ValueError(
            "The FOCUS rollout does not support virtual pipeline parallelism: Slime "
            + "then also aligns micro-batches to microbatch_group_size_per_vp_stage"
        )
    world = _setting(actor, "actor_num_nodes") * _setting(
        actor, "actor_num_gpus_per_node"
    )
    model = (
        _setting(actor, "tensor_model_parallel_size")
        * _setting(actor, "pipeline_model_parallel_size")
        * _setting(actor, "context_parallel_size")
    )
    if world % model:
        raise ValueError(
            f"{world} actor GPUs do not divide into model replicas of {model}"
        )
    return int(world // model)


def required_flags(rollout: str, evaluate: str | None = None) -> list[str]:
    """The Slime flags a FOCUS run needs, given the user's own hook paths.

    ``rollout`` is the dotted path of the step-level rollout function the user
    built with :func:`~focus.integrations.slime.make_rollout`; ``evaluate`` that of
    the per-sample evaluation hook from
    :func:`~focus.integrations.slime.make_evaluate`.
    """
    flags = ["--rollout-function-path", rollout]
    for rule in (*_TRAIN_RULES, *_ROLLOUT_RULES):
        flags.extend(rule.flags)
    if evaluate is not None:
        # Evaluation runs through Slime's own per-sample eval rollout, which calls
        # this hook for every eval prompt.
        flags += [
            "--eval-function-path",
            "slime.rollout.sglang_rollout.generate_rollout",
            "--custom-generate-function-path",
            evaluate,
        ]
    return flags


__all__ = [
    "ADVANTAGE_FUNCTION",
    "PG_LOSS_REDUCER",
    "REWARD_POST_PROCESS",
    "actor_args",
    "check_rollout_args",
    "check_train_args",
    "required_flags",
    "samples_per_step_multiple",
]
