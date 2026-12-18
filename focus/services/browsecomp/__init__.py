"""BrowseComp-Plus retrieval: the ``retriever`` package's server and client.

The search service itself lives in `browsecomp-plus-retriever
<https://github.com/zipJiang/browsecomp-plus-retriever>`_ (installed by
``pip install 'focus[browsecomp]'`` as the ``retriever`` package). This module is the
FOCUS side of it: one import point for the client the BrowseComp environment uses,
and :func:`connect`, which picks training-safe defaults. Setup, indexes and the
multi-node layout: ``focus/services/browsecomp/README.md``.

    from focus.environments.browsercomp_plus import RetrievalArchive
    from focus.services.browsecomp import connect

    async with connect("http://retriever-node:8000") as client:
        archive = RetrievalArchive(client)   # one archive per rollout
        ...
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from retriever.serve.client import RetrieverUnavailable, SearchClient, SearchHit

_INSTALL = (
    "BrowseComp-Plus retrieval needs the `retriever` package: "
    "pip install 'focus[browsecomp]'"
)


def __getattr__(name: str) -> Any:
    if name in {"SearchClient", "RetrieverUnavailable", "SearchHit"}:
        try:
            from retriever.serve import client
        except ImportError as exc:
            raise ImportError(_INSTALL) from exc
        return getattr(client, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def connect(
    base_url: str,
    *,
    max_inflight: int = 32,
    max_retries: int = 5,
    timeout: float = 60.0,
) -> SearchClient:
    """A :class:`SearchClient` for one rollout process; use it as ``async with``.

    ``max_inflight`` is this process's share of the server's capacity: keep the sum
    over all rollout processes at or below the server's ``--max-inflight`` so its
    queue never fills. When retries run out the client raises
    :class:`RetrieverUnavailable`; the BrowseComp environment turns that into a
    dropped/requeued rollout, never into a tool observation.
    """
    try:
        from retriever.serve.client import SearchClient
    except ImportError as exc:
        raise ImportError(_INSTALL) from exc
    return SearchClient(
        base_url, max_inflight=max_inflight, max_retries=max_retries, timeout=timeout
    )


__all__ = ["RetrieverUnavailable", "SearchClient", "SearchHit", "connect"]
