"""Names shared by the reporting modules: result-data root, training runs, eval-doc row names."""
from __future__ import annotations

import json
import os
from collections.abc import Iterable
from typing import Any

from ..cli import Refusal

DEFAULT_DATA_ROOT = "results"             # the released result data, relative to the working directory
SEEDS = (41, 42, 43, 44, 45, 46)          # the six training runs (head seeds)

# Row names of the eval docs: ``<checkpoint>+<cell>[+head_<subset>][<role temperatures>]`` (table in tables.py).
CKPT = "ckpt_epoch0"
DEPLOYED_RT = "+rt0.4_14.4_1.0"             # deployed role temperatures (diversifier 14.4); no suffix = training ones
SOLVER = f"{CKPT}+classical_slot_related"   # the solver: learned intensifier + diversifier, classical Shaw slot
PORTFOLIO = f"{CKPT}+classical_both"        # classical portfolio (cheapest / regret-2 repair draw)
REGRET2 = f"{CKPT}+classical_regret2"       # strongest classical solver (regret-2 repair only)
CAPQ = "+capq"                              # row suffix of a --capacity-tolerance-q run
XML100 = "XML100_S756v2"                    # the XML100 panel (756 instances of the CVRPLIB XML100 set)


def missing_doc(path: str, flag: str = "--data-root") -> Refusal:
    """The one-line refusal of every report subcommand for a missing result document."""
    return Refusal(f"missing result doc {path} (see {flag})")


def load_json(path: str) -> Any:
    """A result document; a missing file is refused with :func:`missing_doc`, and so is a document of a run with
    --capacity-tolerance-q-initial (no paper protocol has it, and its rows keep their names)."""
    if not os.path.exists(path):
        raise missing_doc(path)
    with open(path) as fh:
        doc = json.load(fh)
    if isinstance(doc, dict) and doc.get("capacity_tolerance_q_initial") is not None:
        raise Refusal(f"{path}: run with --capacity-tolerance-q-initial, which no paper protocol has")
    return doc


def require_capacity_tolerance(path: str, dd: dict, on: bool) -> None:
    """The XML100 classical-repair results are run with --capacity-tolerance-q. ``on``: the document must carry it (an
    evaluate document: the top-level ``capacity_tolerance_q`` record and the ``+capq`` suffix on every row; an
    equal-time document: the ``invocation.capacity_tolerance_q`` record and a ``capacity_tolerance_q`` entry in every
    row); otherwise it must not. Refused in one line."""
    if "per_instance" in dd:
        rec, n = dd.get("capacity_tolerance_q"), dd.get("panel_size")
        rows_on = [r.endswith(CAPQ) for r in dd["per_instance"]]
        has = isinstance(rec, dict) and dd.get("capacity_tolerance_q_row_suffix") == CAPQ
    else:
        inv = dd.get("invocation") or {}
        rec, n = inv.get("capacity_tolerance_q"), (inv.get("panel") or {}).get("selected_size")
        cols = dd.get("columns")
        rows = [dict(zip(cols, r, strict=True)) if cols else r for r in dd.get("rows") or []]
        rows_on = [bool(r.get("capacity_tolerance_q")) for r in rows]
        has = isinstance(rec, dict)
    if on and not (has and all(rows_on) and len(rec.get("capacities") or ()) == n):
        raise Refusal(f"{path}: not run with --capacity-tolerance-q (its protocol has it: the capacity_tolerance_q "
                      "record and every row must carry it)")
    if not on and (rec is not None or any(rows_on)):
        raise Refusal(f"{path}: run with --capacity-tolerance-q, which its protocol does not have")


def require_inputs(cmd: str, root: str, rels: Iterable[str]) -> None:
    """Exit with one sentence naming the first missing input of ``cmd`` (paths relative to the data root)."""
    for rel in rels:
        path = os.path.join(root, rel)
        if not os.path.exists(path):
            raise Refusal(f"{cmd}: input {path} not found; some inputs of this subcommand are not part of the "
                          "shipped result data, so place them under --data-root (layout in --help) or point "
                          "--data-root at a directory that has them")
