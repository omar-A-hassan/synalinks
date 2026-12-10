# License Apache 2.0
"""Synalinks wiring: the network lives in a JSON Trainable, and `program.fit()` runs a
weight-space editing session through `WeightSpaceOptimizer`.

The optimizer accepts a patch only if every regression route is unchanged (the
retention gate) and the patch routes identically on disguised copies of the network
(the transfer check), and logs each accepted patch program with its SHA-256.
"""

import hashlib
from typing import Any

import numpy as np

import synalinks
from synalinks.src.optimizers.optimizer import Optimizer  # base class is not exported publicly

from . import editor
from . import loopnet as L
from . import tasks as T


class RouteQuery(synalinks.DataModel):
    n: int
    start: list[int]
    end: list[int]
    edge: dict[str, list[float]]
    query: dict[str, int]
    source: int
    goal: int


class RouteAnswer(synalinks.DataModel):
    path: list[int]
    cost: float  # -1: unreachable; -2: the network returned an invalid route


class NetworkWeights(synalinks.Trainable):
    """One field per tensor (nested dicts would be flattened by the state tree)."""

    edge_fields: list[str]
    node_in: list[Any]
    msg_w1: list[Any]
    msg_b1: list[Any]
    msg_w2: list[Any]
    msg_b2: list[Any]
    upd_w1: list[Any]
    upd_b1: list[Any]
    upd_w2: list[Any]
    upd_b2: list[Any]
    reach_head: list[Any]
    ptr_head: list[Any]
    patches: list[dict[str, str]] = []


def weights_of(variable):
    return L.from_json({k: variable.get(k) for k in ("edge_fields", *L.TENSORS)})


def graph_of(data):
    g = dict(data)
    g["start"], g["end"] = np.asarray(g["start"], dtype=np.intp), np.asarray(g["end"], dtype=np.intp)
    g["edge"] = {k: np.asarray(v, dtype=float) for k, v in g["edge"].items()}
    return g


def query_of(g):
    return RouteQuery(n=g["n"], start=g["start"].tolist(), end=g["end"].tolist(),
                      edge={k: v.tolist() for k, v in g["edge"].items()}, query=dict(g["query"]),
                      source=g["source"], goal=g["goal"])


def answer_of(g, path):
    if path is None:
        return RouteAnswer(path=[], cost=-2.0)
    if not path:
        return RouteAnswer(path=[], cost=-1.0)
    cost = T.path_cost(g, path)
    return RouteAnswer(path=path, cost=-2.0 if cost is None else cost)


def kind_of(g):
    flagged = any(np.any(v) for k, v in g["edge"].items() if k != "cost") or any(g["query"].values())
    return "flagged" if flagged else "clean"


@synalinks.saving.register_synalinks_serializable(package="weight_space_editor")
class LoopNet(synalinks.Module):
    """A route-planning module whose weights are a JSON trainable variable."""

    def __init__(self, weights=None, *, name=None, description=None, trainable=True):
        super().__init__(name=name, description=description, trainable=trainable)
        W = weights if weights is not None else L.to_json(L.checkpoint_a())
        self.network = self.add_variable(
            name="network", data_model=NetworkWeights, initializer=NetworkWeights(**W).get_json())

    async def compute_output_spec(self, inputs):
        return synalinks.SymbolicDataModel(schema=RouteAnswer.get_schema(), name=self.name)

    async def call(self, inputs):
        g = graph_of(inputs.get_json())
        W = weights_of(self.network)
        return synalinks.JsonDataModel(data_model=answer_of(g, L.route(W, g)), name=self.name)


@synalinks.saving.register_synalinks_serializable(package="weight_space_editor")
class WeightSpaceOptimizer(Optimizer):
    """Each training batch is handed to an LLM editor as DEV cases with an evaluation budget.

    Args:
        requirement (str): The behaviour to add, in plain language.
        regression (list): Graphs whose routes must not change; the retention gate.
        llm (callable): `llm(system, prompt) -> (text, usage)`; default headless Claude Haiku.
        budget (int): DEV evaluations per session.
        turns (int): Replies per session.
        disguises (int): Function-identical copies the patch is replayed on before it is
            accepted; 0 disables the transfer check.
    """

    def __init__(self, requirement="", regression=(), llm=None, budget=20, turns=12, disguises=2,
                 **kwargs):
        super().__init__(**kwargs)
        self.requirement, self.regression = requirement, list(regression)
        self.llm = llm or editor.claude_cli("haiku")
        self.budget, self.turns, self.disguises = budget, turns, disguises
        self.sessions = []

    async def build(self, _):
        self.built = True

    async def propose_new_candidates(self, step, trainable_variables, x=None, y=None,
                                     y_pred=None, rewards=None, training=False):
        if rewards is not None and len(rewards) and min(rewards) >= 1:
            return  # the batch is already solved: no session, no tokens
        graphs = [graph_of(q.get_json()) for q in x]
        dev = [(kind_of(g), g) for g in graphs]
        for variable in trainable_variables:
            W = weights_of(variable)
            patch, record = editor.edit(W, dev, self.requirement, self.llm, self.budget, self.turns)
            record["accepted"] = False
            self.sessions.append(record)
            if not patch:
                continue
            W2 = editor.replay(patch, W)
            if any(L.route(W2, g) != L.route(W, g) for g in self.regression):
                record["rejected_by"] = "retention gate"
                continue
            seeds = range(1, self.disguises + 1)
            if self.disguises and editor.transfer_check(patch, W, self.regression + graphs, seeds):
                record["rejected_by"] = "transfer check"
                continue
            record["accepted"] = True
            log = variable.get("patches") + [{"requirement": self.requirement, "source": patch,
                                               "sha256": hashlib.sha256(patch.encode()).hexdigest()}]
            variable.update({**L.to_json(W2), "patches": log})

    def get_config(self):
        return {**super().get_config(), "requirement": self.requirement,
                "budget": self.budget, "turns": self.turns, "disguises": self.disguises}
