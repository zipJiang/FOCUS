"""``python -m focus.services.lean``: serve a Lean project over HTTP, or stage it.

    python -m focus.services.lean serve \\
        --project data/minif2f --repl data/repl/.lake/build/bin/repl \\
        --header-object focus.environments.minif2f:HEADER \\
        --workers 64 --host 0.0.0.0 --port 8100 --stage /tmp/focus-lean

See ``focus/services/lean/README.md``.
"""

from __future__ import annotations

import argparse
import importlib
import logging
import os
import sys
from pathlib import Path


def _header(args: argparse.Namespace) -> str:
    if args.header_file:
        return Path(args.header_file).read_text()
    if args.header_object:
        module, _, attr = args.header_object.partition(":")
        value = getattr(importlib.import_module(module), attr or "HEADER")
        if not isinstance(value, str):
            raise SystemExit(f"{args.header_object} is not a string")
        return value
    return "import Mathlib\n"


def _serve(args: argparse.Namespace) -> None:
    try:
        import uvicorn

        from .server import create_app
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise SystemExit(
            f"{exc}. The Lean HTTP server needs the extra: pip install 'focus[lean]'"
        ) from exc
    from .backend import LocalBackend
    from .stage import stage

    project, repl = Path(args.project), Path(args.repl)
    if args.stage:
        logging.info("staging %s to %s", project, args.stage)
        project, repl = stage(project, repl, Path(args.stage))
    workers = args.workers or max(1, (os.cpu_count() or 2) - 2)
    backend = LocalBackend.create(
        project,
        repl,
        header=_header(args),
        workers=workers,
        timeout=args.timeout,
        max_commands=args.max_commands,
        max_rss_mb=args.max_rss_mb,
    )
    app = create_app(
        backend,
        max_inflight=args.max_inflight or 4 * workers,
        admission_timeout=args.admission_timeout,
    )
    logging.info(
        "serving %s with %d workers on http://%s:%d",
        project,
        workers,
        args.host,
        args.port,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


def _stage(args: argparse.Namespace) -> None:
    from .stage import stage

    project, repl = stage(Path(args.project), Path(args.repl), Path(args.dest))
    print(f"project={project}\nrepl={repl}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m focus.services.lean")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--project", required=True, help="built Lake project")
        p.add_argument("--repl", required=True, help="REPL binary for its toolchain")

    serve = sub.add_parser("serve", help="run the HTTP Lean service")
    common(serve)
    head = serve.add_mutually_exclusive_group()
    head.add_argument("--header-file", help="Lean text every request runs on")
    head.add_argument(
        "--header-object",
        help="module:ATTR holding the header, e.g. focus.environments.minif2f:HEADER",
    )
    serve.add_argument("--workers", type=int, default=0, help="REPLs (default cpus-2)")
    serve.add_argument("--timeout", type=float, default=60.0, help="seconds/request")
    serve.add_argument("--max-commands", type=int, default=256)
    serve.add_argument("--max-rss-mb", type=int, default=16_000)
    serve.add_argument("--max-inflight", type=int, default=0, help="default 4x workers")
    serve.add_argument("--admission-timeout", type=float, default=30.0)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8100)
    serve.add_argument("--stage", help="copy project to this local dir first")
    serve.add_argument("--log-level", default="info")
    serve.set_defaults(run=_serve)

    stage = sub.add_parser("stage", help="copy a built project to local disk")
    common(stage)
    stage.add_argument("--dest", required=True)
    stage.set_defaults(run=_stage)

    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    args.run(args)


if __name__ == "__main__":
    main(sys.argv[1:])
