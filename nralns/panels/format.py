"""Versioned, digest-checked CVRP instance panels.

A panel is a small JSON document holding the exact depot/customer coordinates and
demand ratios of a fixed instance set, plus a SHA-256 digest over its complete
content. Every evaluation reads its instances from a panel (``--panel-path``) and
records :meth:`Panel.reference` in its output. Distances are derived at load time
(``torch.cdist`` over the float32 coordinates) rather than stored.

Uniform panels are created by :mod:`nralns.panels.uniform`; CVRPLIB benchmark
panels are imported by :mod:`nralns.panels.cvrplib`. An imported panel may mix
instance sizes (``distribution.n_customers == "per-instance"``) and carries a
digest-covered per-instance ``cvrplib`` block with the original integer data and the
reference solution.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, cast

import torch

from ..cli import Refusal
from ..instance import CVRPInstance, default_capacity

# Format id and version of the released panel files (both enter every panel digest).
PANEL_FORMAT: Final = "p2-cvrp-panel"
PANEL_VERSION: Final = 1
# ``distribution.n_customers`` of a panel whose instances differ in size.
PER_INSTANCE: Final = "per-instance"
# Per-instance keys every panel instance carries; any other key is an extra block.
_INSTANCE_CORE_KEYS: Final = frozenset({"depot", "coords", "demand"})
# A panel's declared use; the vocabulary of the released panel files' ``role`` field.
PanelRole = Literal[
    "selection-coupled-development",
    "validation-independent-mechanism",
    "independent-confirmation",
    "untouched-final-holdout",
]
PANEL_ROLES: Final[tuple[PanelRole, ...]] = (
    "selection-coupled-development",
    "validation-independent-mechanism",
    "independent-confirmation",
    "untouched-final-holdout",
)


class PanelIntegrityError(Refusal, ValueError):
    """Raised when a panel artifact is malformed or fails its content digest."""


def _canonical_json(value: Any) -> bytes:
    """Canonical UTF-8 representation used exclusively for the content digest."""
    try:
        return json.dumps(
            value, allow_nan=False, ensure_ascii=False, separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise PanelIntegrityError(f"panel content is not canonical JSON: {exc}") from exc


def canonical_json_digest(value: Any) -> str:
    """sha256 of the strict canonical JSON of ``value`` (every panel digest uses it).

    Distinct from :func:`nralns.evaluation.execution.json_digest`: this form refuses NaN/inf
    and leaves non-ASCII text unescaped, so its bytes differ for such values.
    """
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _instance_payload(inst: CVRPInstance) -> dict[str, Any]:
    """Portable scientific identity of an instance (distance is derived)."""
    return {
        "depot": inst.depot.detach().to(device="cpu", dtype=torch.float32).tolist(),
        "coords": inst.coords.detach().to(device="cpu", dtype=torch.float32).tolist(),
        "demand": inst.demand.detach().to(device="cpu", dtype=torch.float32).tolist(),
    }


@dataclass(frozen=True)
class Panel:
    """A verified artifact loaded onto one device."""

    panel_id: str
    role: PanelRole
    content_sha256: str
    instances: list[CVRPInstance]
    generator: dict[str, Any]
    distribution: dict[str, Any]
    source_path: Path
    # Per-instance extra blocks (every instance key but depot/coords/demand, e.g.
    # ``cvrplib``), aligned with ``instances``; empty dicts for a plain panel.
    # Never part of :meth:`reference` (the content digest already covers them).
    instance_blocks: tuple[dict[str, Any], ...] = ()

    @property
    def size(self) -> int:
        return len(self.instances)

    def block(self, index: int, name: str) -> dict[str, Any] | None:
        """Instance ``index``'s extra block ``name`` (e.g. ``"cvrplib"``) or ``None``."""
        if not self.instance_blocks:
            return None
        value = self.instance_blocks[index].get(name)
        return value if isinstance(value, dict) else None

    def reference(self, *, selected_size: int | None = None) -> dict[str, Any]:
        """JSON-ready identity embedded in every consumer's output and cache key."""
        selected = self.size if selected_size is None else selected_size
        if not 0 < selected <= self.size:
            raise ValueError(
                f"selected panel size must be in [1, {self.size}], got {selected}")
        return {
            "format": PANEL_FORMAT,
            "version": PANEL_VERSION,
            "id": self.panel_id,
            "role": self.role,
            "content_sha256": self.content_sha256,
            "artifact_size": self.size,
            "selected_size": selected,
            "source_path": str(self.source_path),
            "generator": self.generator,
            "distribution": self.distribution,
        }


def create_panel_document(
    *,
    panel_id: str,
    role: PanelRole,
    panel_size: int,
    n_customers: int,
    seed: int,
) -> dict[str, Any]:
    """Draw a uniform panel on CPU and attach its SHA-256 digest.

    The document contains no timestamp or host path, so identical arguments under
    the same torch build produce byte-identical saved artifacts.
    """
    panel_id = panel_id.strip()
    if not panel_id:
        raise ValueError("panel_id must be non-empty")
    if role not in PANEL_ROLES:
        raise ValueError(f"unknown panel role {role!r}; expected one of {PANEL_ROLES}")
    if panel_size <= 0:
        raise ValueError(f"panel_size must be positive, got {panel_size}")
    if n_customers <= 0:
        raise ValueError(f"n_customers must be positive, got {n_customers}")
    resolved_capacity = default_capacity(n_customers)

    device = torch.device("cpu")
    generator = torch.Generator(device=device).manual_seed(seed)
    instances = [
        CVRPInstance.random(
            n_customers, device=device, capacity=resolved_capacity,
            generator=generator,
        )
        for _ in range(panel_size)
    ]
    body: dict[str, Any] = {
        "format": PANEL_FORMAT,
        "version": PANEL_VERSION,
        "panel": {
            "id": panel_id,
            "role": role,
            "size": panel_size,
        },
        "generator": {
            "kind": "torch.Generator",
            "device": "cpu",
            "seed": seed,
            "torch_version": torch.__version__,
        },
        "distribution": {
            "kind": "uniform-unit-square-cvrp",
            "n_customers": n_customers,
            "capacity": resolved_capacity,
            "coordinate_dtype": "float32",
            "demand_dtype": "float32",
        },
        "instances": [_instance_payload(inst) for inst in instances],
    }
    return {**body, "content_sha256": canonical_json_digest(body)}


def save_panel_document(path: str | Path, document: dict[str, Any]) -> Path:
    """Validate and atomically save a panel document."""
    path = Path(path).expanduser()
    body = {key: value for key, value in document.items() if key != "content_sha256"}
    supplied = document.get("content_sha256")
    actual = canonical_json_digest(body)
    if supplied != actual:
        raise PanelIntegrityError(
            f"refusing to save panel with invalid digest: expected {actual}, "
            f"found {supplied!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
    return path


def _expect_mapping(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise PanelIntegrityError(f"{label} must be a JSON object")
    return cast(dict[str, Any], value)


def _expect_int(value: Any, label: str, *, positive: bool = False) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise PanelIntegrityError(f"{label} must be an integer")
    if positive and value <= 0:
        raise PanelIntegrityError(f"{label} must be positive")
    return value


def load_panel(path: str | Path, *, device: torch.device | str) -> Panel:
    """Load, digest-check, shape-check, and materialize a panel on ``device``."""
    source = Path(path).expanduser().resolve()
    try:
        document = json.loads(source.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise PanelIntegrityError(f"cannot read panel {source}: {exc}") from exc
    doc = _expect_mapping(document, "panel document")
    supplied_digest = doc.get("content_sha256")
    body = {key: value for key, value in doc.items() if key != "content_sha256"}
    actual_digest = canonical_json_digest(body)
    if supplied_digest != actual_digest:
        raise PanelIntegrityError(
            f"panel digest mismatch for {source}: expected {actual_digest}, "
            f"found {supplied_digest!r}")
    if doc.get("format") != PANEL_FORMAT:
        raise PanelIntegrityError(
            f"unsupported panel format {doc.get('format')!r}; expected {PANEL_FORMAT!r}")
    if doc.get("version") != PANEL_VERSION:
        raise PanelIntegrityError(
            f"unsupported panel version {doc.get('version')!r}; "
            f"expected {PANEL_VERSION}")

    panel_meta = _expect_mapping(doc.get("panel"), "panel")
    panel_id = panel_meta.get("id")
    if not isinstance(panel_id, str) or not panel_id.strip():
        raise PanelIntegrityError("panel.id must be a non-empty string")
    role = panel_meta.get("role")
    if role not in PANEL_ROLES:
        raise PanelIntegrityError(
            f"panel.role must be one of {PANEL_ROLES}, found {role!r}")
    size = _expect_int(panel_meta.get("size"), "panel.size", positive=True)

    distribution = _expect_mapping(doc.get("distribution"), "distribution")
    # A mixed-n panel is shape-checked per instance below; otherwise every instance
    # has the shared positive size.
    n_customers: int | None = (
        None if distribution.get("n_customers") == PER_INSTANCE
        else _expect_int(
            distribution.get("n_customers"), "distribution.n_customers",
            positive=True))
    capacity = distribution.get("capacity")
    if not isinstance(capacity, (int, float)) or isinstance(capacity, bool) or capacity <= 0:
        raise PanelIntegrityError("distribution.capacity must be a positive number")
    generator = _expect_mapping(doc.get("generator"), "generator")
    _expect_int(generator.get("seed"), "generator.seed")

    raw_instances = doc.get("instances")
    if not isinstance(raw_instances, list) or len(raw_instances) != size:
        raise PanelIntegrityError(
            f"instances must contain panel.size={size} entries")

    target = torch.device(device)
    instances: list[CVRPInstance] = []
    blocks: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_instances):
        item = _expect_mapping(raw, f"instances[{index}]")
        try:
            depot = torch.tensor(item["depot"], dtype=torch.float32, device=target)
            coords = torch.tensor(item["coords"], dtype=torch.float32, device=target)
            demand = torch.tensor(item["demand"], dtype=torch.float32, device=target)
        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
            raise PanelIntegrityError(
                f"instances[{index}] has invalid numeric tensors: {exc}") from exc
        if depot.shape != (2,):
            raise PanelIntegrityError(
                f"instances[{index}].depot has shape {tuple(depot.shape)}, expected (2,)")
        if n_customers is None:
            # Per-instance sizes: n_j from coords, which must be a non-empty (n_j, 2).
            if coords.dim() != 2 or coords.size(0) < 1 or coords.size(1) != 2:
                raise PanelIntegrityError(
                    f"instances[{index}].coords has shape {tuple(coords.shape)}, "
                    "expected (n_j, 2) with n_j >= 1 (per-instance n_customers)")
            n_j = int(coords.size(0))
        else:
            n_j = n_customers
        if coords.shape != (n_j, 2):
            raise PanelIntegrityError(
                f"instances[{index}].coords has shape {tuple(coords.shape)}, "
                f"expected ({n_j}, 2)")
        if demand.shape != (n_j,):
            raise PanelIntegrityError(
                f"instances[{index}].demand has shape {tuple(demand.shape)}, "
                f"expected ({n_j},)")
        if not (torch.isfinite(depot).all()
                and torch.isfinite(coords).all()
                and torch.isfinite(demand).all()):
            raise PanelIntegrityError(f"instances[{index}] contains non-finite values")
        if bool((demand <= 0).any()):
            raise PanelIntegrityError(
                f"instances[{index}].demand must contain positive ratios")
        all_coords = torch.cat([depot[None, :], coords], dim=0)
        distance = torch.cdist(
            all_coords, all_coords, compute_mode="donot_use_mm_for_euclid_dist")
        instances.append(CVRPInstance(
            depot=depot, coords=coords, demand=demand, distance=distance))
        blocks.append({
            key: value for key, value in item.items() if key not in _INSTANCE_CORE_KEYS})

    return Panel(
        panel_id=panel_id.strip(),
        role=cast(PanelRole, role),
        content_sha256=actual_digest,
        instances=instances,
        generator=generator,
        distribution=distribution,
        source_path=source,
        instance_blocks=tuple(blocks),
    )


#: ``|ratio x Q - round(ratio x Q)|`` bound below which a float32 demand ratio is
#: read as an exact integer demand.
DEMAND_EXACTNESS_TOL: Final = 1e-4


def exact_integer_demands(
    inst: CVRPInstance, capacity: int, *, tol: float = DEMAND_EXACTNESS_TOL,
) -> list[int]:
    """``round(ratio x Q)`` per customer; refuse a non-integer or out-of-range demand."""
    out: list[int] = []
    for customer, ratio in enumerate(inst.demand.detach().cpu().tolist(), start=1):
        scaled = float(ratio) * capacity
        nearest = round(scaled)
        if not abs(scaled - nearest) < tol:
            raise ValueError(
                f"customer {customer} has demand ratio {ratio!r}; ratio x Q = "
                f"{scaled!r} (Q = {capacity}) is not an integer demand (residual "
                f"{abs(scaled - nearest):.6g} >= {tol:g})")
        if not 0 < nearest <= capacity:
            raise ValueError(
                f"customer {customer} integer demand {nearest} is outside (0, Q={capacity}]")
        out.append(int(nearest))
    return out


def cvrplib_instance_mapping(panel: Panel, index: int) -> tuple[int, list[int]]:
    """``(Q_j, integer demands)`` of panel instance ``index`` from its ``cvrplib`` block.

    Refuses an instance without the block, a non-positive integer ``Q``, a demand
    list of the wrong length, or a block that disagrees with the materialized float32
    ratios (``round(ratio x Q_j)`` must reproduce the block's integers exactly).
    """
    block = panel.block(index, "cvrplib")
    if block is None:
        raise ValueError(
            f"panel {panel.panel_id} instance {index} has no 'cvrplib' block "
            "(per-instance Q and integer demands); only an imported benchmark panel "
            "(nralns.panels.cvrplib) carries one")
    capacity = block.get("Q")
    if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity <= 0:
        raise ValueError(
            f"panel {panel.panel_id} instance {index}: cvrplib.Q must be a positive "
            f"integer, found {capacity!r}")
    demands = block.get("demands")
    inst = panel.instances[index]
    if not isinstance(demands, list) or len(demands) != inst.n_nodes:
        raise ValueError(
            f"panel {panel.panel_id} instance {index}: cvrplib.demands must list "
            f"{inst.n_nodes} integers")
    recovered = exact_integer_demands(inst, capacity)
    if recovered != demands:
        raise ValueError(
            f"panel {panel.panel_id} instance {index}: cvrplib.demands disagree with "
            "round(ratio x Q) of the panel's float32 demand ratios")
    return capacity, [int(d) for d in demands]


def require_single_n(instances: list[CVRPInstance], *, consumer: str) -> int:
    """The one customer count of ``instances``; refuse a mixed-n selection clearly."""
    sizes = sorted({inst.n_nodes for inst in instances})
    if len(sizes) != 1:
        shown = sizes if len(sizes) <= 12 else [*sizes[:12], "..."]
        raise ValueError(
            f"{consumer} needs a single instance size, but the selected panel mixes "
            f"{len(sizes)} sizes {shown} (a distribution.n_customers='per-instance' "
            "panel); select a single-n panel or prefix")
    return sizes[0]


def build_panel_document(
    *,
    panel_id: str,
    role: PanelRole,
    generator: dict[str, Any],
    distribution: dict[str, Any],
    instances: list[dict[str, Any]],
) -> dict[str, Any]:
    """Assemble and digest a panel document from ready per-instance payloads.

    Used for imported panels: each instance dict carries ``depot`` / ``coords`` /
    ``demand`` plus any digest-covered extra block. ``distribution["n_customers"]``
    must be the shared size of every instance or :data:`PER_INSTANCE`.
    """
    panel_id = panel_id.strip()
    if not panel_id:
        raise ValueError("panel_id must be non-empty")
    if role not in PANEL_ROLES:
        raise ValueError(f"unknown panel role {role!r}; expected one of {PANEL_ROLES}")
    if not instances:
        raise ValueError("a panel needs at least one instance")
    declared = distribution.get("n_customers")
    sizes = sorted({len(item["coords"]) for item in instances})
    if declared != PER_INSTANCE and sizes != [declared]:
        raise ValueError(
            f"distribution.n_customers={declared!r} but the instances have sizes "
            f"{sizes}; use {PER_INSTANCE!r} for a mixed-n panel")
    body: dict[str, Any] = {
        "format": PANEL_FORMAT,
        "version": PANEL_VERSION,
        "panel": {"id": panel_id, "role": role, "size": len(instances)},
        "generator": generator,
        "distribution": distribution,
        "instances": instances,
    }
    return {**body, "content_sha256": canonical_json_digest(body)}
