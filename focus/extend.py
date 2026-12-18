"""Interfaces and building blocks for extending FOCUS.

Subclass these to add a search priority (:class:`Priority`), an actor recipe
(:class:`Estimator`), context management (:class:`ContextManager`, :class:`Trigger`),
tools (:class:`BaseTool`), workspaces, branch-point rules, or persistence.
"""

from focus.branching import BranchPoints, EveryDecision, SparseCheckpoints
from focus.context import (
    AnyOf,
    Compaction,
    CompactionResult,
    ContextError,
    ContextManager,
    ContextTools,
    IncompleteCompactionError,
    PromptTokens,
    StateCounter,
    Trigger,
)
from focus.estimation import Advantage, Edge, Estimator
from focus.generation.actions import ActionKind, ActionReader
from focus.generation.dialects import (
    Dialect,
    Issue,
    ParsedTurn,
    Span,
    TurnBuilder,
    register_dialect,
)
from focus.harness.agent import DEFAULT_FINISH_PROMPT
from focus.harness.packing import PackedSequence
from focus.harness.persistence import (
    Checkpointer,
    MemoryCheckpointer,
    SQLiteCheckpointer,
)
from focus.harness.rollout import RolloutState
from focus.harness.tools import BaseTool, FunctionTool, Tool
from focus.harness.tools.budget import RoundBudget
from focus.harness.tools.submission import Submission, SubmitFields, SubmitTool
from focus.harness.turn import Turn
from focus.harness.workspace import (
    InMemoryWorkspace,
    NullWorkspace,
    StorageTool,
    Workspace,
)
from focus.priority import NodeInfo, Priority
from focus.values import NodeValues, TreeValues, tree_values

__all__ = [
    # Search and preparation
    "Priority",
    "NodeInfo",
    "Estimator",
    "Edge",
    "Advantage",
    "TreeValues",
    "NodeValues",
    "tree_values",
    # Dialects, context management, and actions
    "Dialect",
    "TurnBuilder",
    "register_dialect",
    "ParsedTurn",
    "Span",
    "Issue",
    "ActionKind",
    "ActionReader",
    "ContextManager",
    "ContextTools",
    "ContextError",
    "Compaction",
    "CompactionResult",
    "IncompleteCompactionError",
    "Trigger",
    "PromptTokens",
    "StateCounter",
    "AnyOf",
    # Tools, task state, and workspaces
    "BaseTool",
    "FunctionTool",
    "Tool",
    "SubmitTool",
    "Submission",
    "SubmitFields",
    "RoundBudget",
    "Workspace",
    "InMemoryWorkspace",
    "NullWorkspace",
    "StorageTool",
    # Rollouts, branch points, and persistence
    "RolloutState",
    "Turn",
    "PackedSequence",
    "BranchPoints",
    "EveryDecision",
    "SparseCheckpoints",
    "Checkpointer",
    "MemoryCheckpointer",
    "SQLiteCheckpointer",
    "DEFAULT_FINISH_PROMPT",
]
