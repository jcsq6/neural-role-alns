"""Row names and main budget of the ablation reads (h1-ablation, learned-repair); row-name format: tables.py."""
from __future__ import annotations

from ..common import CKPT, DEPLOYED_RT, SOLVER

B_MAIN = 2000
SOLVER_DEPLOYED = SOLVER + DEPLOYED_RT                       # the solver at the deployed role temperatures
SWAP_INT = f"{CKPT}+classical_slot_int_rel{DEPLOYED_RT}"     # intensifier swapped for its classical operator
SWAP_DIV = f"{CKPT}+classical_slot_div_rel{DEPLOYED_RT}"     # diversifier swapped
REM_INT = f"{SOLVER}+head_divrel{DEPLOYED_RT}"               # intensifier removed
REM_DIV = f"{SOLVER}+head_intrel{DEPLOYED_RT}"               # diversifier removed
SOLVER_LR = f"{CKPT}+classical_slot_related_lr{DEPLOYED_RT}"  # the solver's destroy heads with the learned repair head
CD_LR = f"{CKPT}+classical_destroy{DEPLOYED_RT}"             # classical destroy with the learned repair head
