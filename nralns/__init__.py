"""Graph-transformer ALNS CVRP solver with role-specialized learned destroy operators.

The package layering is, from the bottom up:

* :mod:`nralns.instance` -- a single :class:`CVRPInstance` (no batch axis).
* :mod:`nralns.graph` -- the data model: per-instance locally-indexed state
  flattened into one batch graph; owns all index/slot/alignment arithmetic.
* :mod:`nralns.model` -- the learnable modules (backbone, heads, controller) that
  consume the tensors built by :mod:`nralns.graph`.
* :mod:`nralns.search` -- the ALNS search the network is called from (Section 3.6).
* :mod:`nralns.training`, :mod:`nralns.evaluation`, :mod:`nralns.panels`,
  :mod:`nralns.references`, :mod:`nralns.report` -- training, evaluation, panels,
  external references and the paper's tables.

Every step runs through one command, ``nralns <command>`` (``nralns --help`` lists them).
"""
