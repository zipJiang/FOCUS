"""The FOCUS Slime commands.

``flags`` prints the Slime flags a FOCUS run needs::

    python -m focus.integrations.slime flags \\
        --rollout my_task.generate_rollout --evaluate my_task.evaluate

They fix only what the FOCUS advantage path depends on; batch sizes, parallelism,
and the model stay yours, and the rollout re-checks the combination when it starts.

``train`` runs Slime's training with the FOCUS critic
(:mod:`focus.integrations.slime.driver`); its arguments are Slime's, those flags,
and the ``--focus-*`` flags::

    python -m focus.integrations.slime train <Slime's args> $(python -m \\
        focus.integrations.slime flags --rollout my_task.generate_rollout) \\
        --focus-critic dedicated --focus-critic-model M --focus-critic-run-dir D
"""

from __future__ import annotations

import argparse
import shlex
import sys

from focus.integrations.slime._contract import required_flags


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["train"]:
        from focus.integrations.slime.driver import main as train

        train(argv[1:])
        return
    parser = argparse.ArgumentParser(prog="python -m focus.integrations.slime")
    commands = parser.add_subparsers(dest="command", required=True)
    flags = commands.add_parser("flags", help="print the Slime flags FOCUS needs")
    flags.add_argument(
        "--rollout", required=True, help="dotted path of your make_rollout function"
    )
    flags.add_argument(
        "--evaluate", help="dotted path of your make_evaluate hook (optional)"
    )
    commands.add_parser("train", help="train with Slime and the FOCUS critic")
    args = parser.parse_args(argv)
    print(shlex.join(required_flags(args.rollout, args.evaluate)))


if __name__ == "__main__":
    main()
