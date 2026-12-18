"""``python -m focus.services.critic serve``: train and serve the critic.

Launch with Accelerate; rank 0 serves HTTP and the other ranks follow it:

    accelerate launch --config_file critic_fsdp2.yaml -m focus.services.critic serve \\
        --model Qwen/Qwen3.5-4B --run-dir RUN/critic --port 8200

See ``focus/services/critic/README.md``.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path


def _parser() -> argparse.ArgumentParser:
    from focus.services.critic.config import add_learner_arguments

    parser = argparse.ArgumentParser(prog="python -m focus.services.critic")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="train and serve the critic")
    serve.add_argument("--run-dir", required=True, type=Path)
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8200)
    serve.add_argument(
        "--resume", help="checkpoint directory to resume from, or 'latest'"
    )
    serve.add_argument(
        "--save-interval", type=int, help="checkpoint every N trained steps"
    )
    add_learner_arguments(serve)
    return parser


def _serve(args: argparse.Namespace) -> None:
    try:
        import uvicorn

        from focus.services.critic.config import learner_config
        from focus.services.critic.learner import CriticLearner
        from focus.services.critic.server import create_app
        from focus.services.critic.service import (
            CriticService,
            follow,
            load_checkpoint,
        )
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise SystemExit(
            f"{exc}. The critic server needs the extra: pip install 'focus[critic]'"
        ) from exc

    learner = CriticLearner(learner_config(args))
    meta = load_checkpoint(learner, args.run_dir, args.resume) if args.resume else None
    if learner.rank != 0:
        follow(learner)
        return
    service = CriticService(
        learner, run_dir=args.run_dir, save_interval=args.save_interval, meta=meta
    )
    service.start()
    try:
        uvicorn.run(create_app(service), host=args.host, port=args.port)
    finally:
        service.stop()


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    args = _parser().parse_args(argv)
    if args.command == "serve":
        _serve(args)


if __name__ == "__main__":
    main()
