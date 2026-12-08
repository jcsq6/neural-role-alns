"""Create a uniform-random CVRP panel artifact (:mod:`nralns.panels.format`).

Example (the T^100 panel of the paper)::

    nralns panel uniform panels/H_203_100.json \\
        --panel-id H_203_100 --role untouched-final-holdout \\
        --panel-size 320 --n-customers 100 --seed 203000101

Instances are drawn on CPU from one ``torch.Generator`` seeded with ``--seed``, with
capacity ``default_capacity(n)``. The saved document carries the torch version in its
digest-covered generator record, so the same arguments reproduce the file byte for
byte only under the same torch build.
"""

from __future__ import annotations

import argparse
import json
from typing import cast

from .format import (
    PANEL_ROLES,
    PanelRole,
    create_panel_document,
    load_panel,
    save_panel_document,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nralns panel uniform",
        description=(
            "Generate a uniform random panel (Section 4.1, Table 3): --panel-size instances with "
            "--n-customers customers, depot and customers uniform in the unit square, integer demands "
            "uniform in 1..9 and the capacity Q(n) of Eq. (17), all drawn on CPU from one torch "
            "generator seeded with --seed. The panel file carries a content digest that every "
            "command reading it verifies; the same arguments reproduce the file byte for byte under "
            "the same torch build. `nralns reproduce panels --from scratch` prints the paper's panels."))
    parser.add_argument("path", help="output JSON path")
    parser.add_argument("--panel-id", required=True,
                        help="panel name recorded in the file and in every evaluation document, e.g. "
                             "H_203_100 (the paper's T^100)")
    parser.add_argument(
        "--role", required=True, choices=PANEL_ROLES, metavar="ROLE",
        help=f"the panel's declared use, one of {', '.join(PANEL_ROLES)}: a label recorded in "
             "the file (it enters the content digest) and in every evaluation document; it "
             "changes no instance and no result. The paper's evaluation panels (T^n, V_2, "
             "P^100) use untouched-final-holdout, the validation panel V_1 uses "
             "validation-independent-mechanism and the calibration panels C^n "
             "selection-coupled-development")
    parser.add_argument("--panel-size", type=int, default=320,
                        help="number of instances (default: %(default)s)")
    parser.add_argument("--n-customers", type=int, default=100,
                        help="customers per instance, n (default: %(default)s)")
    parser.add_argument("--seed", type=int, required=True,
                        help="generator seed, e.g. 203000101 for T^100")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    document = create_panel_document(
        panel_id=args.panel_id,
        role=cast(PanelRole, args.role),
        panel_size=args.panel_size,
        n_customers=args.n_customers,
        seed=args.seed,
    )
    path = save_panel_document(args.path, document)
    print(json.dumps(load_panel(path, device="cpu").reference(), indent=2))
