r"""Assembly of the solver checkpoint from a backbone donor and per-role destroy heads
(Section 3.7).

The destroy heads are trained separately, one head-training run per role, on one frozen
backbone (``nralns train-head``). The solver checkpoint

    backbone donor (backbone + every non-head tensor) + destroy_heads.0 / .1 / .2
    from the intensifier / diversifier / related donors

is assembled here, fail-closed:

* every donor is a policy checkpoint (top-level ``policy`` state dict + ``config``
  = ``asdict(ArchConfig)``), all with the same ArchConfig and the same policy key
  set / shapes / dtypes;
* every donor's ``backbone.*`` tensors must be byte-equal to the backbone donor's
  (head training keeps the backbone frozen);
* the output is an evaluation directory -- ``config.json`` (the solver configuration:
  the paper's, :func:`~.config.solver_run_config` with the donors' ArchConfig, or a
  given ``--eval-config`` copied verbatim, whose ArchConfig must equal the donors') plus
  ``checkpoints/ckpt_best.pt`` and a byte-identical ``ckpt_epoch0.pt`` -- that
  ``nralns evaluate`` reads directly;
* ``portfolio_manifest.json`` records every donor's path, SHA-256 and embedded
  epoch, which donor each policy prefix came from, and the output SHA-256.

``assemble-check`` checks an assembled directory, each to ``1e-6``:

(i)   The assembled checkpoint reproduces each donor's own per-head outputs on
      the same states and generator: head-h logits, the sampled removal order,
      and the one-step repair value g = (C(s) - mean(C_cheapest, C_regret2)) / C_init
      of the removal. States are policy-free classical-portfolio trajectory
      states (depth 0 and ``CHECK_STATE_DEPTH``), every destruction bucket.
(ii)  Null splice: the assembled checkpoint with all three slots classical
      (the classical-slot loop with slots {0, 1, 2}) equals the ``classical_both`` cell
      on the same instances and seeds (uniform selector).
(iii) Freeze check: the assembled ``backbone.*`` bytes equal the backbone donor's.

``splice-repair`` replaces the repair head of an assembled checkpoint with a pretrained
repair head (``nralns pretrain``) (the learned-repair comparison) and writes a new evaluation
directory with a derived manifest that ``assemble-check`` accepts.

Usage (training run 41; ``runs/`` holds its head-training and pretraining runs)::

    nralns assemble --backbone runs/intensifier_s41/checkpoints/ckpt_last.pt \
        --intensifier runs/intensifier_s41/checkpoints/ckpt_last.pt \
        --diversifier runs/diversifier_s41/checkpoints/ckpt_last.pt \
        --related runs/intensifier_s41/checkpoints/ckpt_last.pt -o runs/s41
    nralns assemble-check runs/s41 --device cpu
    nralns splice-repair --base-checkpoint checkpoints/s41/checkpoints/ckpt_epoch0.pt \
        --donor-checkpoint runs/pretrain_s41/checkpoints/ckpt_best.pt \
        --donor-sha256 "$(sha256sum runs/pretrain_s41/checkpoints/ckpt_best.pt | cut -d ' ' -f 1)" \
        --output-dir runs/s41_learned_repair
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any, cast

import torch

from ..cli import Refusal
from ..evaluation.checkpoint import PolicyHolder, load_policy_checkpoint
from ..evaluation.execution import sha256_file
from ..evaluation.paired import _run_policy
from ..graph import collate
from ..instance import CVRPInstance
from ..model import ALNSPolicy
from ..panels.format import PanelIntegrityError, canonical_json_digest, load_panel
from ..search.alns import ALNSInstance, make_sa_accept
from ..search.operators import cheapest_insertion, regret2_insertion
from ..search.selection import uniform_selector
from ..search.variants import ClassicalALNS
from .config import ArchRunConfig, SavedRunConfig, solver_run_config

CHECK_TOL = 1e-6
SLOTS: tuple[str, ...] = ("intensifier", "diversifier", "related")   # destroy_heads index order
BACKBONE_PREFIX = "backbone."
MANIFEST_NAME = "portfolio_manifest.json"
# Format id of the manifest, and the name ``stage_a`` the manifest and the assembled
# checkpoint give the backbone donor: both are part of the released result files.
MANIFEST_FORMAT = "p2-phased-portfolio-assembly"
MANIFEST_VERSION = 1
# File name of the check record: part of the released result files.
CHECKS_NAME = "instrument_gates.json"
OUT_EPOCH = 0
OUT_CHECKPOINTS = ("ckpt_best.pt", f"ckpt_epoch{OUT_EPOCH}.pt")
# Check sizes: instances for check (i) (each read at depth 0 and CHECK_STATE_DEPTH),
# panel prefix, rollout budget and continuation seeds for check (ii).
CHECK_SEED = 20260923
CHECK_STATES = 16
CHECK_STATE_DEPTH = 25
CHECK_PANEL_SIZE = 8
CHECK_BUDGET = 100
CHECK_ROLLOUT_SEEDS = 2


class AssemblyError(Refusal, RuntimeError):
    """A fail-closed donor / configuration / integrity error."""


def _head_prefix(slot: int) -> str:
    return f"destroy_heads.{slot}."


# ---------------------------------------------------------------------------
# Checkpoint I/O and byte-level comparison
# ---------------------------------------------------------------------------
def _existing_file(raw: str | Path, label: str) -> Path:
    try:
        path = Path(raw).expanduser().resolve(strict=True)
    except OSError as exc:
        raise AssemblyError(f"cannot resolve {label} {raw}: {exc}") from exc
    if not path.is_file():
        raise AssemblyError(f"{label} is not a regular file: {path}")
    return path


def _load_donor(path: Path, label: str) -> dict[str, Any]:
    """Load a policy checkpoint and validate its ``policy`` / ``config``."""
    try:
        # weights_only=False: a donor may be a head-training ckpt_last.pt, which holds pickled training state.
        state = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:                                   # noqa: BLE001 -- fail closed
        raise AssemblyError(f"cannot load {label} checkpoint {path}: {exc}") from exc
    if not isinstance(state, Mapping):
        raise AssemblyError(f"{label} checkpoint {path} is not a mapping")
    policy = state.get("policy")
    if not isinstance(policy, Mapping) or not policy:
        raise AssemblyError(f"{label} checkpoint {path} has no 'policy' state dict")
    for key, value in policy.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise AssemblyError(
                f"{label} checkpoint {path} policy[{key!r}] is not a named tensor")
    if not isinstance(state.get("config"), Mapping):
        raise AssemblyError(
            f"{label} checkpoint {path} has no embedded 'config' (asdict(ArchConfig))")
    return dict(state)


def tensor_bytes_equal(left: torch.Tensor, right: torch.Tensor) -> bool:
    """dtype / shape / layout equal and raw element bytes equal (NaN bits included)."""
    if (left.dtype != right.dtype or tuple(left.shape) != tuple(right.shape)
            or left.layout != right.layout):
        return False
    lb = left.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    rb = right.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    return bool(torch.equal(lb, rb))


def _prefix_keys(policy: Mapping[str, Any], prefix: str) -> list[str]:
    return [k for k in policy if k.startswith(prefix)]


def freeze_check(policy: Mapping[str, torch.Tensor],
                 base_policy: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    """Check (iii): the assembled ``backbone.*`` tensors byte-equal the backbone donor's."""
    keys = _prefix_keys(policy, BACKBONE_PREFIX)
    a_keys = _prefix_keys(base_policy, BACKBONE_PREFIX)
    mismatch: str | None = None
    if not a_keys:
        mismatch = "backbone donor has no backbone.* tensors"
    elif keys != a_keys:
        mismatch = "backbone.* key sets / order differ"
    else:
        for key in a_keys:
            if not tensor_bytes_equal(policy[key], base_policy[key]):
                mismatch = f"{key}: tensor bytes differ"
                break
    return {"verdict": "PASS" if mismatch is None else "FAIL",
            "backbone_tensor_count": len(a_keys),
            "first_mismatch": mismatch}


def _arch_fields(config: Mapping[str, Any]) -> dict[str, Any]:
    """The ArchConfig fields of a checkpoint ``config`` (decode modes likewise): the
    released checkpoints also carry settings without effect on the model, ignored."""
    from ..graph import ArchConfig, DecodeMode

    known = {f.name for f in fields(ArchConfig)}
    mode_keys = {f.name for f in fields(DecodeMode)}
    out = {k: v for k, v in config.items() if k in known}
    if "decode_modes" in out:
        out["decode_modes"] = [{k: v for k, v in m.items() if k in mode_keys}
                               for m in out["decode_modes"]]
    return out


def _canonical_arch(config: Mapping[str, Any]) -> str:
    return json.dumps(_arch_fields(config), sort_keys=True, separators=(",", ":"), default=str)


def _arch_diff(left: Mapping[str, Any], right: Mapping[str, Any]) -> list[str]:
    left, right = _arch_fields(left), _arch_fields(right)
    keys = sorted(set(left) | set(right))
    return [k for k in keys
            if json.dumps(left.get(k), sort_keys=True, default=str)
            != json.dumps(right.get(k), sort_keys=True, default=str)]


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------
def assemble_policy(stage_a: Mapping[str, Any], head_donors: Mapping[int, Mapping[str, Any]],
                    ) -> tuple[OrderedDict[str, torch.Tensor], dict[str, Any]]:
    """The assembled policy: the backbone donor's tensors, ``destroy_heads.i`` from donor i.

    Refuses (``AssemblyError``) unless every donor has the backbone donor's key set,
    shapes, dtypes and ArchConfig, and byte-equal ``backbone.*`` tensors. Returns
    ``(policy, provenance)``; provenance lists, per donor, which non-owned top-level
    prefixes (e.g. an unused repair head) differ from the backbone donor --
    informational, since only the backbone is shared by the destroy heads.
    """
    a_policy = stage_a["policy"]
    keys = list(a_policy)
    if sorted(head_donors) != list(range(len(SLOTS))):
        raise AssemblyError(f"need exactly one donor per slot {SLOTS}")
    backbone_keys = _prefix_keys(a_policy, BACKBONE_PREFIX)
    if not backbone_keys:
        raise AssemblyError("backbone donor has no backbone.* tensors")
    a_arch = _canonical_arch(stage_a["config"])
    provenance: dict[str, Any] = {}
    for slot, donor in sorted(head_donors.items()):
        name = SLOTS[slot]
        d_policy = donor["policy"]
        if set(d_policy) != set(keys):
            missing = sorted(set(keys) - set(d_policy))[:5]
            extra = sorted(set(d_policy) - set(keys))[:5]
            raise AssemblyError(f"{name} donor policy keys differ from the backbone donor "
                                f"(missing {missing}, extra {extra})")
        if _canonical_arch(donor["config"]) != a_arch:
            raise AssemblyError(
                f"{name} donor ArchConfig differs from the backbone donor in "
                f"{_arch_diff(stage_a['config'], donor['config'])}")
        for key in keys:
            a_t, d_t = a_policy[key], d_policy[key]
            if (tuple(a_t.shape) != tuple(d_t.shape) or a_t.dtype != d_t.dtype
                    or a_t.layout != d_t.layout):
                raise AssemblyError(f"{name} donor policy[{key!r}] shape/dtype/layout "
                                    "differs from the backbone donor")
        for key in backbone_keys:
            if not tensor_bytes_equal(a_policy[key], d_policy[key]):
                raise AssemblyError(
                    f"{name} donor backbone differs from the backbone donor's at "
                    f"{key!r}: the backbone must stay frozen")
        head_keys = _prefix_keys(d_policy, _head_prefix(slot))
        if not head_keys:
            raise AssemblyError(f"{name} donor has no {_head_prefix(slot)}* tensors")
        top = sorted({k.split(".", 1)[0] for k in keys} - {"backbone", "destroy_heads"})
        other_heads = [_head_prefix(s) for s in range(len(SLOTS)) if s != slot]
        provenance[name] = {
            "head_tensor_count": len(head_keys),
            "head_bytes_equal_stage_a": all(
                tensor_bytes_equal(a_policy[k], d_policy[k]) for k in head_keys),
            "non_owned_prefixes_differing_from_stage_a": [
                p for p in [*(f"{t}." for t in top), *other_heads]
                if any(not tensor_bytes_equal(a_policy[k], d_policy[k])
                       for k in _prefix_keys(d_policy, p))],
        }
    out: OrderedDict[str, torch.Tensor] = OrderedDict((k, a_policy[k]) for k in keys)
    for slot, donor in head_donors.items():
        for key in _prefix_keys(donor["policy"], _head_prefix(slot)):
            out[key] = donor["policy"][key]
    return out, provenance


def _validate_eval_config(text: str, base_config: Mapping[str, Any]):
    """Parse and check the evaluation config; returns the RunConfig."""
    try:
        run_config = SavedRunConfig.model_validate_json(text).config
    except Exception as exc:                                   # noqa: BLE001 -- fail closed
        raise AssemblyError(f"eval config is not a valid RunConfig: {exc}") from exc
    arch = asdict(run_config.arch_config.to_arch_config())
    diff = _arch_diff(arch, base_config)
    if diff:
        raise AssemblyError(f"eval config ArchConfig differs from the donors in {diff}")
    return run_config


def _donor_record(path: Path, sha: str, state: Mapping[str, Any]) -> dict[str, Any]:
    epoch = state.get("epoch")
    return {"checkpoint": str(path), "checkpoint_sha256": sha,
            "embedded_epoch": epoch if isinstance(epoch, (int, str)) else None}


def _solver_config_text(base_config: Mapping[str, Any]) -> str:
    """The paper's solver configuration for the backbone donor's architecture."""
    try:
        arch = ArchRunConfig.model_validate(dict(base_config))
    except Exception as exc:                                   # noqa: BLE001 -- fail closed
        raise AssemblyError(f"backbone donor config is not an ArchConfig: {exc}") from exc
    return json.dumps(solver_run_config(arch).model_dump(mode="json"), indent=2) + "\n"


def assemble(base_path: str | Path, head_paths: Mapping[str, str | Path],
             eval_config_path: str | Path | None, out_dir: str | Path) -> dict[str, Any]:
    """Write the assembled checkpoint directory; returns the written manifest.

    Without ``eval_config_path`` the directory's ``config.json`` is the paper's solver
    configuration with the backbone donor's architecture.
    """
    a_path = _existing_file(base_path, "backbone donor")
    paths = {name: _existing_file(head_paths[name], f"{name} checkpoint") for name in SLOTS}
    cfg_path = (None if eval_config_path is None
                else _existing_file(eval_config_path, "eval config"))
    out = Path(out_dir).expanduser()
    out = out if out.is_absolute() else Path.cwd() / out
    if os.path.lexists(out):
        raise AssemblyError(f"output directory already exists; refusing it: {out}")

    shas = {"stage_a": sha256_file(a_path), **{n: sha256_file(p) for n, p in paths.items()}}
    stage_a = _load_donor(a_path, "backbone donor")
    if cfg_path is None:
        cfg_text = _solver_config_text(stage_a["config"])
        cfg_sha = hashlib.sha256(cfg_text.encode("utf-8")).hexdigest()
    else:
        cfg_sha = sha256_file(cfg_path)
        cfg_text = cfg_path.read_text(encoding="utf-8")
    donors = {n: (stage_a if p == a_path else _load_donor(p, n)) for n, p in paths.items()}
    run_config = _validate_eval_config(cfg_text, stage_a["config"])
    policy, provenance = assemble_policy(
        stage_a, {i: donors[name] for i, name in enumerate(SLOTS)})
    # Strict load into the evaluation architecture: every key present, every shape right.
    ALNSPolicy(run_config.arch_config.to_arch_config()).load_state_dict(policy, strict=True)
    for label, path, sha in [("stage_a", a_path, shas["stage_a"]),
                             *((n, paths[n], shas[n]) for n in SLOTS)]:
        if sha256_file(path) != sha:
            raise AssemblyError(f"{label} checkpoint changed while being read: {path}")
    if cfg_path is not None and sha256_file(cfg_path) != cfg_sha:
        raise AssemblyError(f"eval config changed while being read: {cfg_path}")

    state = {
        "epoch": OUT_EPOCH,
        "config": copy.deepcopy(dict(stage_a["config"])),
        "run_config": json.loads(cfg_text),
        "policy": policy,
        "portfolio_sources": {k: {"checkpoint": str(a_path if k == "stage_a" else paths[k]),
                                  "checkpoint_sha256": v} for k, v in shas.items()},
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(prefix=f".{out.name}.assemble-", dir=str(out.parent)))
    promoted = False
    try:
        (staged / "checkpoints").mkdir()
        main_ckpt = staged / "checkpoints" / OUT_CHECKPOINTS[0]
        torch.save(state, main_ckpt)
        for alias in OUT_CHECKPOINTS[1:]:
            shutil.copyfile(main_ckpt, staged / "checkpoints" / alias)
        (staged / "config.json").write_text(cfg_text, encoding="utf-8")
        # Verify the written bytes, not the in-memory dict.
        written = _load_donor(main_ckpt, "written")
        w_policy = written["policy"]
        if list(w_policy) != list(stage_a["policy"]):
            raise AssemblyError("written policy keys/order differ from the backbone donor")
        head_sources = {_head_prefix(i): donors[n]["policy"] for i, n in enumerate(SLOTS)}
        for key, tensor in w_policy.items():
            source = next((pol for pre, pol in head_sources.items() if key.startswith(pre)),
                          stage_a["policy"])
            if not tensor_bytes_equal(tensor, source[key]):
                raise AssemblyError(f"written policy[{key!r}] is not byte-equal to "
                                    "its donor")
        freeze = freeze_check(w_policy, stage_a["policy"])
        if freeze["verdict"] != "PASS":
            raise AssemblyError(f"written checkpoint fails the freeze check: {freeze}")
        ckpt_sha = sha256_file(main_ckpt)
        for alias in OUT_CHECKPOINTS[1:]:
            if sha256_file(staged / "checkpoints" / alias) != ckpt_sha:
                raise AssemblyError(f"checkpoint alias {alias} is not byte-identical")
        manifest: dict[str, Any] = {
            "format": MANIFEST_FORMAT,
            "version": MANIFEST_VERSION,
            "slots": {str(i): n for i, n in enumerate(SLOTS)},
            "sources": {
                "stage_a": _donor_record(a_path, shas["stage_a"], stage_a),
                **{n: _donor_record(paths[n], shas[n], donors[n]) for n in SLOTS},
            },
            "prefix_sources": {
                BACKBONE_PREFIX: "stage_a",
                **{_head_prefix(i): n for i, n in enumerate(SLOTS)},
                "<every other policy tensor>": "stage_a",
            },
            "donor_provenance": provenance,
            "eval_config": {"source": "built-in" if cfg_path is None else str(cfg_path),
                            "sha256": cfg_sha, "relative_path": "config.json"},
            "output": {
                # Recorded key name of the released manifests: the run directory.
                "attempt_dir": str(out),
                "checkpoints": {a: f"checkpoints/{a}" for a in OUT_CHECKPOINTS},
                "checkpoint_sha256": ckpt_sha,
                "embedded_epoch": OUT_EPOCH,
                "policy_tensor_count": len(w_policy),
            },
            "integrity": {
                "donor_policy_key_sets_identical": True,
                "donor_arch_configs_identical": True,
                "donor_backbones_byte_equal_stage_a": True,
                "head_tensors_byte_equal_donor": True,
                "non_head_tensors_byte_equal_stage_a": True,
                "freeze_check": freeze,
                "strict_load_into_eval_arch": True,
                "all_checks_passed": True,
            },
        }
        (staged / MANIFEST_NAME).write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if os.path.lexists(out):
            raise AssemblyError(f"output directory appeared during assembly: {out}")
        out.mkdir(exist_ok=False)
        for name in ("checkpoints", "config.json", MANIFEST_NAME):
            (staged / name).rename(out / name)
        promoted = True
        staged.rmdir()
        return manifest
    finally:
        if not promoted and staged.exists():
            shutil.rmtree(staged)


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
def _load_policy(arch, policy_sd: Mapping[str, torch.Tensor], device: torch.device):
    policy = ALNSPolicy(arch)
    policy.load_state_dict(policy_sd, strict=True)
    return policy.to(device).eval()


@torch.no_grad()
def head_probe(policy, slot: int, insts: list, *, depth: int, seed: int,
               tau0: float, tau_end: float, horizon: int) -> dict[str, list]:
    """Per-head outputs of ``policy`` on policy-free classical-portfolio states.

    States: every instance at its initial construction (depth 0) and after
    ``depth`` iterations of the classical destroy portfolio x cheapest / regret-2 repair under SA
    (``ClassicalALNS`` with a seeded uniform selector -- its trajectory never reads
    the policy, so every policy sees the identical states). At each state and every
    destruction bucket, with a generator seeded from ``(seed, stratum, bucket)``,
    records head ``slot``'s per-customer logits, the removal order its learned
    decode samples (``ALNSInstance._destroy``: Plackett-Luce, or seed + growth for
    the related head), and the one-step value g of that removal (exact mean over cheapest and regret-2).
    """
    copies = [CVRPInstance(depot=i.depot, coords=i.coords, demand=i.demand,
                           distance=i.distance) for i in insts]
    alns = ClassicalALNS(copies, policy)
    alns.accept = make_sa_accept(tau0, tau_end)
    alns.total_iters = horizon
    c_init = list(alns.costs)
    device = alns.device
    B = len(copies)
    walk = torch.Generator(device=device).manual_seed(seed)
    walk_sel = uniform_selector(alns.cfg, device, B, walk)
    out: dict[str, list] = {"logits": [], "orders": [], "g": []}
    done = 0
    for stratum in (0, depth):
        while done < stratum:
            alns.step(walk_sel, generator=walk)
            done += 1
        for bucket in range(len(alns.cfg.destruction_buckets)):
            gen = torch.Generator(device=device).manual_seed(
                seed * 1_000_003 + stratum * 101 + bucket)
            search_x = alns._search_tokens()
            igraphs = [s.instance_graph(search_x=search_x[b], generator=gen)
                       for b, s in enumerate(alns.snaps)]
            rep = policy.backbone.encode_dynamic(alns.static_repr, collate(alns.cfg, igraphs))
            logits = policy.destroy_heads[slot](rep)
            head = torch.full((B,), slot, dtype=torch.long, device=device)
            bk = torch.full((B,), bucket, dtype=torch.long, device=device)
            orders = ALNSInstance._destroy(alns, rep, head, bk, gen)
            for b, snap in enumerate(alns.snaps):
                base = rep.layout.cust_prefix[b]
                out["logits"].append(logits[base:base + snap.inst.n_nodes].detach().cpu())
                removed = set(orders[b])
                partial = [kept for r in snap.routes
                           if (kept := [c for c in r if c not in removed])]
                inst_cpu = alns._cpu_insts[b]
                c_mix = 0.5 * (
                    float(inst_cpu.solution_cost(cheapest_insertion(inst_cpu, partial, orders[b])))
                    + float(inst_cpu.solution_cost(regret2_insertion(inst_cpu, partial, orders[b]))))
                out["orders"].append(list(orders[b]))
                out["g"].append((alns.costs[b] - c_mix) / c_init[b])
    return out


def check_head_reproduction(assembled_sd: Mapping[str, torch.Tensor],
                            donor_sds: Mapping[int, Mapping[str, torch.Tensor]],
                            arch, insts: list, *, depth: int, seed: int, tau0: float,
                            tau_end: float, horizon: int, device: torch.device,
                            ) -> dict[str, Any]:
    """Check (i): the assembled head-h outputs equal donor h's own, for every slot in ``donor_sds``."""
    assembled_policy = _load_policy(arch, assembled_sd, device)
    per_slot: dict[str, Any] = {}
    for slot, donor_sd in sorted(donor_sds.items()):
        donor = _load_policy(arch, donor_sd, device)
        a, b = (head_probe(pol, slot, insts, depth=depth, seed=seed + slot, tau0=tau0,
                           tau_end=tau_end, horizon=horizon)
                for pol in (donor, assembled_policy))
        logit_diff = max(float((x - y).abs().max()) if x.numel() else 0.0
                         for x, y in zip(a["logits"], b["logits"], strict=True))
        g_diff = max(abs(x - y) for x, y in zip(a["g"], b["g"], strict=True))
        orders_equal = a["orders"] == b["orders"]
        ok = logit_diff <= CHECK_TOL and g_diff <= CHECK_TOL and orders_equal
        per_slot[SLOTS[slot]] = {
            "verdict": "PASS" if ok else "FAIL",
            "n_probes": len(a["g"]),
            "max_abs_logit_diff": logit_diff,
            "max_abs_g_diff": g_diff,
            "orders_equal": orders_equal,
            "donor_mean_g": sum(a["g"]) / len(a["g"]),
        }
    verdict = "PASS" if all(v["verdict"] == "PASS" for v in per_slot.values()) else "FAIL"
    return {"verdict": verdict, "tolerance": CHECK_TOL, "slots": per_slot}


def rollout_costs(trainer, alns_cls, insts: list, run_config, *, budget: int,
                  seeds: list[int]) -> list[list[float]]:
    """Per-seed best-so-far costs after ``budget`` iterations through the paired evaluation's loop."""
    return [_run_policy(trainer, insts, [budget], run_config.optimization,
                        run_config.training.deploy_horizon, s, alns_cls=alns_cls)[budget]
            for s in seeds]


def _max_diff(a: list[list[float]], b: list[list[float]]) -> float:
    return max(abs(x - y) for ra, rb in zip(a, b, strict=True)
               for x, y in zip(ra, rb, strict=True))


def check_null_splice(trainer, insts: list, run_config, *, budget: int,
                      seeds: list[int]) -> dict[str, Any]:
    """Check (ii): all three slots <- classical equals ``classical_both`` (uniform selector)."""
    from ..search.variants import ClassicalALNS, ClassicalSlotALNS

    class AllSlotsClassicalALNS(ClassicalSlotALNS):
        CLASSICAL_SLOTS = frozenset({0, 1, 2})

    splice = rollout_costs(trainer, AllSlotsClassicalALNS, insts, run_config,
                           budget=budget, seeds=seeds)
    both = rollout_costs(trainer, ClassicalALNS, insts, run_config, budget=budget, seeds=seeds)
    diff = _max_diff(splice, both)
    return {"verdict": "PASS" if diff <= CHECK_TOL else "FAIL", "tolerance": CHECK_TOL,
            "max_abs_cost_diff": diff, "budget": budget, "seeds": seeds,
            "n_instances": len(insts), "selector": "uniform"}


def run_checks(out_dir: str | Path, *, device: str = "cpu",
               panel_path: str | None = None) -> dict[str, Any]:
    """Run checks (i)-(iii) on an assembled directory, re-reading every file from disk.

    Check (ii) runs on ``panel_path``'s prefix, else on the prefix of the evaluation
    config's validation stream (the paired evaluation's default panel).
    """
    out_dir = Path(out_dir).expanduser().resolve()
    manifest = json.loads((out_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    if manifest.get("format") != MANIFEST_FORMAT:
        raise AssemblyError(f"{out_dir} is not an assembled portfolio")
    out_ckpt = out_dir / manifest["output"]["checkpoints"][OUT_CHECKPOINTS[0]]
    if sha256_file(out_ckpt) != manifest["output"]["checkpoint_sha256"]:
        raise AssemblyError(f"assembled checkpoint changed since assembly: {out_ckpt}")
    donor_states: dict[str, dict[str, Any]] = {}
    for label, record in manifest["sources"].items():
        path = Path(record["checkpoint"])
        if not path.is_file() or sha256_file(path) != record["checkpoint_sha256"]:
            raise AssemblyError(f"{label} donor missing or changed since assembly: {path}")
        donor_states[label] = _load_donor(path, label)
    run_config = SavedRunConfig.model_validate_json(
        (out_dir / "config.json").read_text(encoding="utf-8")).config
    arch = run_config.arch_config.to_arch_config()
    assembled = _load_donor(out_ckpt, "assembled")
    torch_device = torch.device(device)
    opt = run_config.optimization

    gate_iii = freeze_check(assembled["policy"], donor_states["stage_a"]["policy"])
    trainer = PolicyHolder(arch, device=device)
    samples = run_config.training.samples
    probe_insts = trainer.build_val_insts(samples, CHECK_STATES, CHECK_SEED)
    gate_i = check_head_reproduction(
        assembled["policy"], {i: donor_states[n]["policy"] for i, n in enumerate(SLOTS)},
        arch, probe_insts, depth=CHECK_STATE_DEPTH, seed=CHECK_SEED, tau0=opt.sa_tau0,
        tau_end=opt.sa_tau_end, horizon=run_config.training.deploy_horizon,
        device=torch_device)
    if panel_path is not None:
        panel_insts = load_panel(panel_path, device=trainer.device).instances[:CHECK_PANEL_SIZE]
    else:
        val_seed = run_config.training.val_seed
        assert val_seed is not None
        panel_insts = trainer.build_val_insts(
            samples, max(run_config.training.val_size, CHECK_PANEL_SIZE),
            val_seed)[:CHECK_PANEL_SIZE]
    load_policy_checkpoint(trainer, out_ckpt)
    # the paired evaluation's continuation-seed schedule.
    seeds = [9000 + 137 * s for s in range(CHECK_ROLLOUT_SEEDS)]
    gate_ii = check_null_splice(trainer, panel_insts, run_config, budget=CHECK_BUDGET,
                                seeds=seeds)
    gates = {"i_head_reproduction": gate_i, "ii_null_splice": gate_ii,
             "iii_freeze_check": gate_iii}
    verdict = ("PASS" if all(g["verdict"] == "PASS" for g in gates.values())
               else "FAIL")
    # The released instrument_gates.json format: ``phi_dir`` / ``phi_checkpoint_sha256``
    # name the assembled directory and its checkpoint.
    result = {
        "format": "p2-phased-portfolio-instrument-gates", "version": 1,
        "verdict": verdict, "phi_dir": str(out_dir),
        "phi_checkpoint_sha256": manifest["output"]["checkpoint_sha256"],
        "params": {"device": device, "n_states": CHECK_STATES,
                   "state_depth": CHECK_STATE_DEPTH, "gate_seed": CHECK_SEED,
                   "panel_size": CHECK_PANEL_SIZE, "panel_path": panel_path,
                   "budget": CHECK_BUDGET, "n_seeds": CHECK_ROLLOUT_SEEDS},
        "gates": gates,
    }
    target = out_dir / CHECKS_NAME
    if os.path.lexists(target):
        raise AssemblyError(f"check record already exists; refusing it: {target}")
    target.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
    return result


# ---------------------------------------------------------------------------
# Repair-head splice
# ---------------------------------------------------------------------------
SPLICE_MANIFEST_NAME = "splice_manifest.json"
SPLICE_FORMAT = "p2-policy-checkpoint-splice"
SPLICE_VERSION = 1
SPLICE_COMPONENT = "repair_head"
SPLICE_PREFIX = "repair_head."
SPLICE_TENSOR_COUNT = 9        # repair-head tensors, buffers included
_SHA256_HEX = frozenset("0123456789abcdef")


def _canonical_json_sha256(value: Any) -> str:
    # The panels' strict canonical JSON, not execution.json_digest: it refuses NaN/inf
    # and keeps non-ASCII text unescaped, so its bytes differ for such values.
    try:
        return canonical_json_digest(value)
    except PanelIntegrityError as exc:
        raise AssemblyError(
            "base checkpoint run_config is not canonical-JSON serializable") from exc


def _first_object_difference(left: Any, right: Any, path: str) -> str | None:
    """The first recursive byte/value mismatch between two checkpoint payloads."""
    if isinstance(left, torch.Tensor) or isinstance(right, torch.Tensor):
        if not isinstance(left, torch.Tensor) or not isinstance(right, torch.Tensor):
            return f"{path}: tensor/non-tensor type mismatch"
        return None if tensor_bytes_equal(left, right) else f"{path}: tensor bytes differ"
    if type(left) is not type(right):
        return f"{path}: type differs ({type(left).__name__} vs {type(right).__name__})"
    if isinstance(left, Mapping):
        if list(left) != list(right):
            return f"{path}: mapping keys/order differ"
        for key in left:
            mismatch = _first_object_difference(left[key], right[key], f"{path}[{key!r}]")
            if mismatch is not None:
                return mismatch
        return None
    if isinstance(left, (list, tuple)):
        if len(left) != len(right):
            return f"{path}: sequence length differs ({len(left)} vs {len(right)})"
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            mismatch = _first_object_difference(a, b, f"{path}[{index}]")
            if mismatch is not None:
                return mismatch
        return None
    if isinstance(left, float):
        # Bitwise, so NaN payloads and signed zeros count.
        same = struct.pack("!d", left) == struct.pack("!d", right)
        return None if same else f"{path}: float bytes differ"
    if isinstance(left, (str, bytes, int, bool, type(None))):
        return None if left == right else f"{path}: value differs"
    raise AssemblyError(f"unsupported checkpoint object at {path}: {type(left).__name__}")


def _validate_splice_source(state: Mapping[str, Any], checkpoint: Path) -> Mapping[str, Any]:
    for key in ("config", "run_config", "policy"):
        if key not in state:
            raise AssemblyError(f"checkpoint {checkpoint} lacks top-level {key!r}")
    if state["run_config"] is None:
        raise AssemblyError(f"checkpoint {checkpoint} has a null embedded run_config")
    _canonical_json_sha256(state["run_config"])
    return state["policy"]


def _splice_keys(base_policy: Mapping[str, torch.Tensor],
                 donor_policy: Mapping[str, torch.Tensor]) -> list[str]:
    """The base's repair-head keys, after checking both policies are interchangeable."""
    if set(base_policy) != set(donor_policy):
        missing = sorted(set(base_policy) - set(donor_policy))
        extra = sorted(set(donor_policy) - set(base_policy))
        raise AssemblyError("base/donor policy key sets differ: "
                            f"missing from donor={missing}, extra in donor={extra}")
    keys = [k for k in base_policy if k.startswith(SPLICE_PREFIX)]
    donor_keys = [k for k in donor_policy if k.startswith(SPLICE_PREFIX)]
    if set(keys) != set(donor_keys):
        raise AssemblyError(f"base/donor {SPLICE_PREFIX!r} key sets differ")
    if len(keys) != SPLICE_TENSOR_COUNT or len(donor_keys) != SPLICE_TENSOR_COUNT:
        raise AssemblyError(
            f"{SPLICE_PREFIX!r} must contain exactly {SPLICE_TENSOR_COUNT} tensors "
            f"including buffers; found base={len(keys)}, donor={len(donor_keys)}")
    for key, b in base_policy.items():
        d = donor_policy[key]
        if tuple(b.shape) != tuple(d.shape) or b.dtype != d.dtype or b.layout != d.layout:
            raise AssemblyError(f"policy[{key!r}] shape/dtype/layout differs between "
                                "base and donor")
    return keys


def _verify_spliced(written: Mapping[str, Any], base: Mapping[str, Any],
                    donor: Mapping[str, Any], spliced: list[str]) -> tuple[list[str], int]:
    """Check the reloaded output; returns (non-policy keys, spliced tensors that changed)."""
    out_policy, base_policy, donor_policy = written["policy"], base["policy"], donor["policy"]
    if list(written) != list(base):
        raise AssemblyError("written checkpoint top-level keys/order differ from base")
    if list(out_policy) != list(base_policy):
        raise AssemblyError("written policy keys/order differ from base")
    spliced_set = set(spliced)
    for key, tensor in out_policy.items():
        source = "donor" if key in spliced_set else "base"
        expected = donor_policy[key] if key in spliced_set else base_policy[key]
        if not tensor_bytes_equal(tensor, expected):
            raise AssemblyError(f"written policy[{key!r}] is not byte-equal to {source}")
    non_policy = [key for key in base if key != "policy"]
    for key in non_policy:
        mismatch = _first_object_difference(written[key], base[key], f"checkpoint[{key!r}]")
        if mismatch is not None:
            raise AssemblyError(mismatch)
    changed = sum(not tensor_bytes_equal(out_policy[k], base_policy[k]) for k in spliced)
    return non_policy, changed


def _derived_assembly_manifest(base_manifest: Mapping[str, Any], *, base_manifest_path: Path,
                               base_manifest_sha256: str, base_checkpoint: Path,
                               base_sha256: str, donor_checkpoint: Path, donor_sha256: str,
                               changed: int, output_dir: Path, output_sha256: str,
                               policy_tensor_count: int) -> dict[str, Any]:
    """The base's portfolio manifest re-pointed at the spliced checkpoint.

    ``sources`` (the donors the checks read) and ``eval_config`` stay the base's, so ``assemble-check``
    runs on the spliced directory; ``output`` names the spliced checkpoint, and a
    ``splice`` record names the donor. The repair head is a non-head tensor of the
    assembly, so the splice can only falsify ``non_head_tensors_byte_equal_stage_a``;
    the base's own integrity block is kept under ``splice.base_integrity``.
    """
    manifest = copy.deepcopy(dict(base_manifest))
    base_integrity = copy.deepcopy(base_manifest.get("integrity", {}))
    integrity = copy.deepcopy(dict(base_integrity))
    claim = "non_head_tensors_byte_equal_stage_a"
    integrity[claim] = bool(base_integrity.get(claim)) and changed == 0
    integrity["splice_applied"] = True
    manifest["integrity"] = integrity
    manifest["prefix_sources"] = {**manifest.get("prefix_sources", {}),
                                  SPLICE_PREFIX: "splice.donor"}
    manifest["output"] = {
        # Recorded key name of the released manifests: the run directory.
        "attempt_dir": str(output_dir),
        "checkpoints": {a: f"checkpoints/{a}" for a in OUT_CHECKPOINTS},
        "checkpoint_sha256": output_sha256,
        "embedded_epoch": OUT_EPOCH,
        "policy_tensor_count": policy_tensor_count,
    }
    manifest["splice"] = {
        "splice_manifest": SPLICE_MANIFEST_NAME,
        "component": SPLICE_COMPONENT,
        "prefix": SPLICE_PREFIX,
        "tensor_count": SPLICE_TENSOR_COUNT,
        "substituted_tensors_differing_from_base_count": changed,
        "donor": {"checkpoint": str(donor_checkpoint), "checkpoint_sha256": donor_sha256},
        "base": {
            "checkpoint": str(base_checkpoint),
            "checkpoint_sha256": base_sha256,
            "portfolio_manifest": str(base_manifest_path),
            "portfolio_manifest_sha256": base_manifest_sha256,
        },
        "base_output": copy.deepcopy(base_manifest.get("output")),
        "base_integrity": base_integrity,
    }
    return manifest


def splice_repair_head(base_checkpoint: str | Path, donor_checkpoint: str | Path,
                       donor_sha256: str, output_dir: str | Path) -> dict[str, Any]:
    """Copy an assembled directory with its repair head replaced by the donor's.

    ``base_checkpoint`` is ``<assembled dir>/checkpoints/ckpt_epoch0.pt``; the donor
    (a backbone-pretraining checkpoint) must hash to ``donor_sha256`` before it is unpickled.
    Everything except the repair-head tensors is the base's, byte for byte,
    including the embedded ``run_config`` and the copied ``config.json``. Writes
    ``checkpoints/{ckpt_epoch0,ckpt_best}.pt``, ``config.json``, a derived
    ``portfolio_manifest.json`` and ``splice_manifest.json``; returns the latter.
    """
    base_ckpt = _existing_file(base_checkpoint, "base checkpoint")
    donor_ckpt = _existing_file(donor_checkpoint, "donor checkpoint")
    out = Path(output_dir).expanduser()
    out = out if out.is_absolute() else Path.cwd() / out
    if os.path.lexists(out):
        raise AssemblyError(f"output directory already exists; refusing it: {out}")
    out = out.resolve(strict=False)
    if os.path.lexists(out):
        raise AssemblyError(f"resolved output directory already exists; refusing it: {out}")
    if base_ckpt.parent.name != "checkpoints":
        raise AssemblyError(f"base checkpoint must be in <dir>/checkpoints/: {base_ckpt}")
    base_dir = base_ckpt.parent.parent
    base_config = base_dir / "config.json"
    if not base_config.is_file():
        raise AssemblyError(f"base directory has no config.json: {base_config}")
    base_config_sha256 = sha256_file(base_config)
    expected_donor_sha256 = donor_sha256.strip().lower()
    if len(expected_donor_sha256) != 64 or not set(expected_donor_sha256) <= _SHA256_HEX:
        raise AssemblyError(f"--donor-sha256 must be a full SHA-256, got {donor_sha256!r}")

    manifest_path = base_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        raise AssemblyError(f"base directory has no {MANIFEST_NAME}: {base_dir}")
    manifest_sha256 = sha256_file(manifest_path)
    try:
        base_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AssemblyError(f"cannot read base manifest {manifest_path}: {exc}") from exc
    if (not isinstance(base_manifest, dict)
            or base_manifest.get("format") != MANIFEST_FORMAT
            or not isinstance(base_manifest.get("sources"), dict)
            or not isinstance(base_manifest.get("output"), dict)):
        raise AssemblyError(f"base manifest is not a {MANIFEST_FORMAT!r} manifest: "
                            f"{manifest_path}")

    # Check the donor's identity before unpickling it.
    donor_sha = sha256_file(donor_ckpt)
    if donor_sha != expected_donor_sha256:
        raise AssemblyError(f"donor SHA-256 mismatch: expected {expected_donor_sha256}, "
                            f"found {donor_sha} at {donor_ckpt}")
    base_sha = sha256_file(base_ckpt)
    if base_manifest["output"].get("checkpoint_sha256") != base_sha:
        raise AssemblyError(
            "base checkpoint is not the one its manifest describes: manifest "
            f"{base_manifest['output'].get('checkpoint_sha256')!r}, base {base_sha}")
    base_state = _load_donor(base_ckpt, "base")
    donor_state = base_state if base_ckpt == donor_ckpt else _load_donor(donor_ckpt, "donor")
    base_policy = _validate_splice_source(base_state, base_ckpt)
    donor_policy = _validate_splice_source(donor_state, donor_ckpt)
    epoch = base_state.get("epoch")
    if type(epoch) is not int or epoch != OUT_EPOCH:
        raise AssemblyError(f"base checkpoint must embed epoch {OUT_EPOCH}, found {epoch!r}")
    spliced = _splice_keys(base_policy, donor_policy)
    out_policy = cast(dict[str, torch.Tensor], copy.copy(base_policy))
    for key in spliced:
        out_policy[key] = donor_policy[key]
    out_state = copy.copy(base_state)
    out_state["policy"] = out_policy
    if sha256_file(base_ckpt) != base_sha:
        raise AssemblyError(f"base checkpoint changed while being read: {base_ckpt}")
    if sha256_file(donor_ckpt) != donor_sha:
        raise AssemblyError(f"donor checkpoint changed while being read: {donor_ckpt}")

    out.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(tempfile.mkdtemp(prefix=f".{out.name}.splice-", dir=str(out.parent)))
    promoted = False
    try:
        (staged / "checkpoints").mkdir()
        epoch_name, best_name = OUT_CHECKPOINTS[1], OUT_CHECKPOINTS[0]
        main_ckpt = staged / "checkpoints" / epoch_name
        torch.save(out_state, main_ckpt)
        written = _load_donor(main_ckpt, "written")
        non_policy, changed = _verify_spliced(written, base_state, donor_state, spliced)
        if written.get("epoch") != OUT_EPOCH:
            raise AssemblyError(f"written checkpoint epoch is {written.get('epoch')!r}")
        best = staged / "checkpoints" / best_name
        shutil.copyfile(main_ckpt, best)
        out_sha = sha256_file(main_ckpt)
        if sha256_file(best) != out_sha:
            raise AssemblyError(f"{best_name} is not a byte copy")
        if sha256_file(base_config) != base_config_sha256:
            raise AssemblyError(f"base config.json changed while being read: {base_config}")
        shutil.copyfile(base_config, staged / "config.json")
        out_config_sha256 = sha256_file(staged / "config.json")
        if out_config_sha256 != base_config_sha256:
            raise AssemblyError("copied config.json is not byte-identical to the base")

        policy_tensor_count = len(written["policy"])
        manifest: dict[str, Any] = {
            "format": SPLICE_FORMAT,
            "version": SPLICE_VERSION,
            "component": SPLICE_COMPONENT,
            "prefix": SPLICE_PREFIX,
            "expected_tensor_count": SPLICE_TENSOR_COUNT,
            "tensor_count": len(spliced),
            "substituted_keys": spliced,
            "policy_tensor_count": policy_tensor_count,
            "non_substituted_tensor_count": policy_tensor_count - len(spliced),
            "non_policy_top_level_keys": non_policy,
            "substituted_tensors_differing_from_base_count": changed,
            "sources": {
                "base": {
                    # Recorded key name of the released manifests: the run directory.
                    "attempt_dir": str(base_dir),
                    "checkpoint": str(base_ckpt),
                    "checkpoint_sha256": base_sha,
                    "config_json": str(base_config),
                    "config_json_sha256": base_config_sha256,
                    "embedded_epoch": base_state["epoch"],
                },
                "donor": {
                    "checkpoint": str(donor_ckpt),
                    "checkpoint_sha256": donor_sha,
                    "expected_checkpoint_sha256": expected_donor_sha256,
                    "expected_checkpoint_sha256_source": "--donor-sha256",
                    "embedded_epoch": donor_state.get("epoch"),
                },
            },
            "output": {
                # Recorded key name of the released manifests: the run directory.
                "attempt_dir": str(out),
                "checkpoint": str(out / "checkpoints" / epoch_name),
                "relative_checkpoint": f"checkpoints/{epoch_name}",
                "checkpoint_sha256": out_sha,
                "best_checkpoint_copy": {
                    "checkpoint": str(out / "checkpoints" / best_name),
                    "relative_checkpoint": f"checkpoints/{best_name}",
                    "checkpoint_sha256": out_sha,
                },
                "config_json": str(out / "config.json"),
                "relative_config_json": "config.json",
                "config_json_sha256": out_config_sha256,
                "embedded_epoch": written["epoch"],
                "portfolio_manifest": MANIFEST_NAME,
            },
            "run_config_provenance": {
                "selection": "base_checkpoint.top_level.run_config",
                "base_checkpoint_sha256": base_sha,
                "canonical_json_sha256": _canonical_json_sha256(base_state["run_config"]),
                "preserved_in_output": True,
            },
            "integrity": {
                "donor_sha256_matches_expected": True,
                "policy_key_sets_identical": True,
                "policy_shapes_identical": True,
                "policy_dtypes_identical": True,
                "prefix_key_sets_identical": True,
                "substituted_tensor_count_exact": True,
                "substituted_tensors_byte_equal_donor": True,
                "non_substituted_policy_tensors_byte_equal_base": True,
                "non_policy_top_level_objects_byte_equal_base": True,
                "base_embedded_run_config_byte_equal": True,
                "base_embedded_config_byte_equal": True,
                "base_config_json_copied_verbatim": True,
                "all_checks_passed": True,
            },
        }
        if sha256_file(manifest_path) != manifest_sha256:
            raise AssemblyError(f"base manifest changed while being read: {manifest_path}")
        derived = _derived_assembly_manifest(
            base_manifest, base_manifest_path=manifest_path,
            base_manifest_sha256=manifest_sha256, base_checkpoint=base_ckpt,
            base_sha256=base_sha, donor_checkpoint=donor_ckpt, donor_sha256=donor_sha,
            changed=changed, output_dir=out, output_sha256=out_sha,
            policy_tensor_count=policy_tensor_count)
        (staged / MANIFEST_NAME).write_text(
            json.dumps(derived, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (staged / SPLICE_MANIFEST_NAME).write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if os.path.lexists(out):
            raise AssemblyError(f"output directory appeared during the splice: {out}")
        out.mkdir(exist_ok=False)
        for name in ("checkpoints", "config.json", SPLICE_MANIFEST_NAME, MANIFEST_NAME):
            (staged / name).rename(out / name)
        promoted = True
        staged.rmdir()
        return manifest
    finally:
        if not promoted and staged.exists():
            shutil.rmtree(staged)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nralns",
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    asm = sub.add_parser(
        "assemble", help="assemble the final checkpoint directory",
        description=(
            "Assemble the solver checkpoint (Section 3.7): the backbone and every other non-head "
            "tensor from --backbone, destroy heads 0, 1 and 2 from the --intensifier, --diversifier "
            "and --related checkpoints. The heads were trained separately on one frozen backbone, "
            "so every donor must carry the same architecture and backbone bytes; the assembly "
            "refuses otherwise. Writes a new run directory that `nralns evaluate` reads: "
            "config.json (the paper's solver configuration with the donors' architecture, or "
            "--eval-config), checkpoints/ckpt_epoch0.pt with an identical ckpt_best.pt, and "
            "portfolio_manifest.json (every donor's path and SHA-256). Check the result with "
            "`nralns assemble-check`."))
    asm.add_argument("--backbone", required=True,
                     help="checkpoint supplying the backbone and every other non-head tensor; the "
                          "paper passes the intensifier's head-training checkpoint, whose backbone "
                          "is the frozen pretrained one")
    for idx, name in enumerate(SLOTS[:2]):
        asm.add_argument(f"--{name}", required=True,
                         help=f"head-training checkpoint supplying destroy_heads.{idx} ({name})")
    asm.add_argument("--related", required=True,
                     help="checkpoint supplying destroy_heads.2 (the related slot, which the solver "
                          "runs as classical Shaw removal; the paper passes the --backbone checkpoint)")
    asm.add_argument("--eval-config", default=None,
                     help="a solver config.json to copy verbatim (default: write the "
                          "paper's solver configuration with the backbone's architecture)")
    asm.add_argument("-o", "--out-dir", required=True, help="new output directory")
    check = sub.add_parser(
        "assemble-check", help="run checks (i)-(iii) on an assembled directory",
        description=(
            "Check an assembled solver directory, each to 1e-6: (i) the assembled checkpoint "
            "reproduces every donor head's logits, sampled removal orders and one-step repair values "
            "on the same policy-free classical states; (ii) with all three slots classical it equals "
            "the classical portfolio (evaluation cell classical_both) on the same instances and "
            "rollout streams; (iii) its backbone bytes equal the backbone donor's. Writes the record "
            "to instrument_gates.json in the directory and exits with status 2 unless every check "
            "passes."))
    check.add_argument("out_dir", metavar="RUN_DIR",
                       help="the assembled directory (nralns assemble -o, or nralns splice-repair "
                            "--output-dir)")
    check.add_argument("--device", default="cpu",
                       help="torch device the checks run on (default: %(default)s)")
    check.add_argument("--panel-path", default=None,
                       help=f"panel whose first {CHECK_PANEL_SIZE} instances check (ii) runs on "
                            "(default: the same number of instances of the solver configuration's "
                            "validation stream)")
    spl = sub.add_parser(
        "splice-repair", help="replace the repair head of an assembled checkpoint",
        description=(
            "Replace the repair head of an assembled solver with a pretrained one (the learned-repair "
            "comparison of Section 5.9.2): every tensor except repair_head.* is the base "
            "checkpoint's, byte for byte, and the repair head is the donor's. The donor file must "
            "hash to --donor-sha256 before it is loaded. Writes a new run directory with the "
            "base's config.json, checkpoints/ckpt_epoch0.pt and ckpt_best.pt, a derived "
            "portfolio_manifest.json and splice_manifest.json; evaluate its learned repair with "
            "the evaluation cells classical_slot_related_lr and classical_destroy."))
    spl.add_argument("--base-checkpoint", required=True,
                     help="the assembled solver, <run dir>/checkpoints/ckpt_epoch0.pt")
    spl.add_argument("--donor-checkpoint", required=True,
                     help="checkpoint supplying repair_head.*: a pretraining checkpoint (nralns pretrain)")
    spl.add_argument("--donor-sha256", required=True,
                     help="SHA-256 the donor file must have")
    spl.add_argument("--output-dir", required=True, help="new output directory")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "assemble":
            result = assemble(args.backbone, {n: getattr(args, n) for n in SLOTS},
                              args.eval_config, args.out_dir)
        elif args.command == "assemble-check":
            result = run_checks(args.out_dir, device=args.device, panel_path=args.panel_path)
        else:
            result = splice_repair_head(args.base_checkpoint, args.donor_checkpoint,
                                        args.donor_sha256, args.output_dir)
    except OSError as exc:
        raise Refusal(str(exc)) from exc
    json.dump(result, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 2 if args.command == "assemble-check" and result["verdict"] != "PASS" else 0
