"""Conversions between Slime's samples and FOCUS's problems, policies, and records."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import copy
from functools import lru_cache
from types import MappingProxyType
from typing import Any

from focus.generation.policy import PolicyFormat
from focus.generation.slime import SlimePolicy
from focus.integrations.common import Problem
from focus.preparation.records import LANE_KEY


@lru_cache(maxsize=4)
def _format(checkpoint: str, profile: str | None) -> PolicyFormat:
    return PolicyFormat.resolve(checkpoint, profile=profile)


def policy_for(args: Any, *, profile: str | None = None) -> SlimePolicy:
    """The policy Slime's router serves: ``args.hf_checkpoint`` behind its URL."""
    from slime.utils.http_utils import post

    checkpoint = args.hf_checkpoint
    url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}/generate"
    return SlimePolicy(post, url, model=checkpoint, format=_format(checkpoint, profile))


def problem_of(sample: Any) -> Problem:
    """A Slime sample as a :class:`Problem`: its prompt, label, index, and metadata."""
    return Problem(
        prompt=sample.prompt,
        label=sample.label,
        id=sample.index,
        metadata=MappingProxyType(dict(sample.metadata or {})),
    )


def respond(
    source: Any,
    tokens: Sequence[int],
    mask: Sequence[bool],
    logprobs: Sequence[float],
    start: int,
    tokenizer: Any,
) -> Any:
    """A copy of ``source`` whose response is ``tokens[start:]``.

    Slime's sample is prompt plus response: ``loss_mask`` and ``rollout_log_probs``
    cover the response only. ``source`` is not changed.
    """
    sample = copy(source)
    sample.metadata = dict(source.metadata or {})
    sample.tokens = list(tokens)
    sample.response_length = len(tokens) - start
    sample.response = tokenizer.decode(sample.tokens[start:], skip_special_tokens=True)
    sample.loss_mask = [int(m) for m in mask[start:]]
    sample.rollout_log_probs = list(logprobs[start:])
    sample.status = sample.Status.COMPLETED
    return sample


def to_sample(
    record: Mapping[str, Any], source: Any, tokenizer: Any, *, rollout_id: int
) -> Any:
    """One actor record as a Slime ``Sample``, response-aligned.

    The response starts at the first generated token. Later conditioning tokens --
    tool results, say -- stay in the response with loss mask zero. ``reward`` is the
    record's FOCUS weight, unchanged. Every span of one tree gets the same
    ``rollout_id``, so Slime keeps them in one optimizer step and counts the tree
    once toward ``--global-batch-size``.
    """
    if record["metadata"][LANE_KEY] != "actor":
        raise ValueError("Only actor records belong in the policy training batch")
    mask, tokens, logprobs = record["loss_mask"], record["tokens"], record["logprobs"]
    if not (len(mask) == len(tokens) == len(logprobs)):
        raise ValueError("Misaligned actor record")
    if True not in mask:
        raise ValueError("Expected a trainable segment")
    start = mask.index(True)
    if start == 0:
        raise ValueError("An actor segment must follow conditioning context")
    sample = respond(source, tokens, mask, logprobs, start, tokenizer)
    sample.metadata["focus"] = record["metadata"]
    sample.reward = float(record["reward"])
    sample.rollout_id = rollout_id
    return sample


def padding_sample(template: Any) -> Any:
    """A two-token sample that trains nothing, in ``template``'s tree.

    Its loss mask is zero and its reward is zero, so its policy loss and gradient are
    exactly zero; it shares ``template``'s ``rollout_id``, so its step and that step's
    tree count are unchanged. It exists only to make a step's sample count divisible
    the way Slime's micro-batch scheduler requires.
    """
    sample = copy(template)
    sample.metadata = dict(template.metadata or {})
    sample.metadata["focus"] = {LANE_KEY: "actor", "padding": True}
    sample.tokens = list(template.tokens[:2])
    sample.response_length = 1
    sample.response = ""
    sample.loss_mask = [0]
    sample.rollout_log_probs = [0.0]
    sample.reward = 0.0
    return sample


__all__ = ["padding_sample", "policy_for", "problem_of", "respond", "to_sample"]
