"""Random streams, scalar draws and the deterministic-compute switch.

The equal-iteration evaluation drives a whole batch of rollouts from one
``torch.Generator``. Equal-time runs and the per-role trainer's held-out probe use
:class:`ComponentRNG` instead: a stateless factory per (panel, instance,
continuation) that derives an independent generator for every absolute iteration
and stochastic component, so a change in one component's draws cannot shift
another's.

The scalar draws (:func:`randint`, :func:`rand`, :func:`biased_rank`) take an optional
``torch.Generator``; :func:`enable_determinism` is the training command's
``--deterministic``.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from typing import ClassVar, Literal

import torch

RNGComponent = Literal["graph", "arm", "destroy", "repair", "acceptance"]
"""One independently seeded stochastic component of an ALNS iteration."""

COMPONENT_RNG_SCHEME = "sha256-63bit-v1"
"""Seed-derivation scheme identifier, recorded in result documents."""

_COMPONENTS: tuple[RNGComponent, ...] = (
    "graph", "arm", "destroy", "repair", "acceptance")
_MAX_TORCH_SEED = (1 << 63) - 1


@dataclass(frozen=True)
class StepGenerators:
    """The generators of one instance at one absolute iteration.

    Each is freshly seeded from (panel, instance, continuation, iteration,
    component). ``graph`` drives the Laplacian sign flip, isolated from the four
    action components.
    """

    absolute_iteration: int
    graph: torch.Generator
    arm: torch.Generator
    destroy: torch.Generator
    repair: torch.Generator
    acceptance: torch.Generator

    def generator(self, component: RNGComponent) -> torch.Generator:
        """This step's generator for ``component``."""
        return getattr(self, component)


@dataclass(frozen=True)
class ComponentRNG:
    """Stateless stream factory for one instance of a panel and one reading.

    Args:
        panel: panel identifier or content digest.
        instance: instance id within the panel (normally its panel index).
        continuation: reading id; replicate readings use distinct values, and the
            compared arms (treatments) share it.
        device: device of the generators.

    One factory serves one single-rollout :class:`~nralns.search.alns.ALNSInstance`::

        streams = component_rng.for_iteration(alns.iter)
        selector = uniform_selector(cfg, device, 1, streams.arm)
        alns.step(selector, generator=streams)
    """

    panel: str
    instance: str | int
    continuation: str | int
    device: torch.device | str = torch.device("cpu")
    scheme: ClassVar[str] = COMPONENT_RNG_SCHEME

    def __post_init__(self) -> None:
        if not self.panel:
            raise ValueError("component RNG panel identity must be non-empty")
        if isinstance(self.instance, bool) or not isinstance(self.instance, (str, int)):
            raise TypeError("component RNG instance must be a string or integer")
        if isinstance(self.continuation, bool) or not isinstance(
                self.continuation, (str, int)):
            raise TypeError("component RNG continuation must be a string or integer")
        object.__setattr__(self, "device", torch.device(self.device))

    def seed_for(self, absolute_iteration: int, component: RNGComponent) -> int:
        """Seed of one (iteration, component) key.

        SHA-256 of the canonical JSON key tuple, truncated to 63 bits (Python's
        ``hash`` is randomized per process).
        """
        if absolute_iteration < 0:
            raise ValueError("absolute_iteration must be non-negative")
        if component not in _COMPONENTS:
            raise ValueError(f"unknown RNG component {component!r}")
        payload = json.dumps(
            [self.scheme, self.panel, self.instance, self.continuation,
             absolute_iteration, component],
            ensure_ascii=True, separators=(",", ":"))
        digest = hashlib.sha256(payload.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], byteorder="big") & _MAX_TORCH_SEED

    def generator(self, absolute_iteration: int,
                  component: RNGComponent) -> torch.Generator:
        """A freshly seeded generator for one (iteration, component) key."""
        return torch.Generator(device=self.device).manual_seed(
            self.seed_for(absolute_iteration, component))

    def for_iteration(self, absolute_iteration: int) -> StepGenerators:
        """The generators of one absolute ALNS iteration."""
        return StepGenerators(
            absolute_iteration=absolute_iteration,
            graph=self.generator(absolute_iteration, "graph"),
            arm=self.generator(absolute_iteration, "arm"),
            destroy=self.generator(absolute_iteration, "destroy"),
            repair=self.generator(absolute_iteration, "repair"),
            acceptance=self.generator(absolute_iteration, "acceptance"),
        )

    def identity(self) -> dict[str, str | int]:
        """JSON-ready identity of the factory, recorded in result documents."""
        return {
            "scheme": self.scheme,
            "panel": self.panel,
            "instance": self.instance,
            "continuation": self.continuation,
        }


GeneratorSource = torch.Generator | StepGenerators | ComponentRNG | None
"""Randomness accepted by :meth:`nralns.search.alns.ALNSInstance.step`: one shared
generator, one step's bundle, or a factory."""


def resolve_step_generators(
        source: GeneratorSource, absolute_iteration: int,
        ) -> torch.Generator | StepGenerators | None:
    """Expand a factory into this iteration's bundle; other sources pass through."""
    if isinstance(source, ComponentRNG):
        return source.for_iteration(absolute_iteration)
    return source


def component_generator(
        source: torch.Generator | StepGenerators | None,
        component: RNGComponent,
        ) -> torch.Generator | None:
    """``component``'s generator of a bundle; a single generator serves every component."""
    if isinstance(source, StepGenerators):
        return source.generator(component)
    return source


def enable_determinism() -> None:
    """Bit-reproducible compute on one machine (the training CLI's ``--deterministic``).

    Enforces torch's deterministic-algorithm mode (raising on any kernel without a
    deterministic implementation instead of silently using a nondeterministic one) and
    disables cuDNN autotuning, so two runs with the same seed and configuration produce
    bit-identical tensors on the same machine. cuBLAS reads ``CUBLAS_WORKSPACE_CONFIG``
    when CUDA initialises, so this must run before the first CUDA operation; an exported
    value is kept, otherwise ``:4096:8`` is set.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False


def gen_device(generator: torch.Generator | None) -> torch.device:
    """The device a draw from ``generator`` must run on (CPU for the global stream)."""
    return generator.device if generator is not None else torch.device("cpu")


def randint(high: int, generator: torch.Generator | None) -> int:
    """Uniform integer in ``[0, high)``."""
    return int(torch.randint(high, (1,), generator=generator,
                             device=gen_device(generator)).item())


def rand(generator: torch.Generator | None) -> float:
    """Uniform float in ``[0, 1)``."""
    return float(torch.rand((1,), generator=generator,
                            device=gen_device(generator)).item())


def biased_rank(n: int, p: float, generator: torch.Generator | None) -> int:
    """Rank ``floor(rand**p * n)`` into a best-first list of length ``n``.

    ``p = 1`` is uniform; ``p > 1`` biases toward rank 0 (the best candidate). The
    selection rule of Ropke & Pisinger (2006) for the hand-crafted destroy operators.
    """
    return min(int((rand(generator) ** p) * n), n - 1)
