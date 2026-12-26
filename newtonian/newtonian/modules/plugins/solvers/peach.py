
from __future__ import annotations

from dataclasses import fields
import logging

import newton
import warp as wp

from newtonian.modules.plugins.solvers.base import BODY_QDD, SOLVERS, Solver


_LOG = logging.getLogger(__name__)
_EXPECTED_NEWTON = "1.9.0"
_EXPECTED_WARP = "1.20.1"


def _check_versions() -> None:
    """
    Warns if the active Newton or Warp versions differ from the pinned versions.
    """
    nv = getattr(newton, "__version__", "unknown")
    wv = getattr(wp, "__version__", "unknown")
    if nv != _EXPECTED_NEWTON:
        _LOG.warning("peach solver expects newton==%s, found %s", _EXPECTED_NEWTON, nv)
    if wv != _EXPECTED_WARP:
        _LOG.warning("peach solver expects warp-lang==%s, found %s", _EXPECTED_WARP, wv)


def _build_config(args: dict, config_cls, contact_cls, terrain_cls):
    """
    Builds a validated ``SolverPeachConfig`` from flat or nested YAML solver arguments.
    """
    top_names = {f.name for f in fields(config_cls)} - {"contact", "terrain"}
    contact_names = {f.name for f in fields(contact_cls)}
    terrain_names = {f.name for f in fields(terrain_cls)}

    top_kwargs: dict = {}
    contact_kwargs: dict = dict(args["contact"]) if isinstance(args.get("contact"), dict) else {}
    terrain_kwargs: dict = dict(args["terrain"]) if isinstance(args.get("terrain"), dict) else {}

    unknown: list[str] = []
    for key, value in args.items():
        if key in ("contact", "terrain"):
            if not isinstance(value, dict):
                raise ValueError(f"solver.peach.{key} must be a mapping, got {type(value).__name__}")
            continue
        if key in top_names:
            top_kwargs[key] = value
        elif key in contact_names:
            contact_kwargs[key] = value
        elif key.startswith("terrain_") and key[len("terrain_"):] in terrain_names:
            terrain_kwargs[key[len("terrain_"):]] = value
        else:
            unknown.append(key)

    if unknown:
        raise ValueError(f"unknown solver.peach argument(s): {sorted(unknown)}")
    bad_contact = set(contact_kwargs) - contact_names
    if bad_contact:
        raise ValueError(f"unknown solver.peach.contact argument(s): {sorted(bad_contact)}")
    bad_terrain = set(terrain_kwargs) - terrain_names
    if bad_terrain:
        raise ValueError(f"unknown solver.peach.terrain argument(s): {sorted(bad_terrain)}")

    if "bounds" in terrain_kwargs and terrain_kwargs["bounds"] is not None:
        terrain_kwargs["bounds"] = tuple(terrain_kwargs["bounds"])

    cfg = config_cls(
        **top_kwargs,
        contact=contact_cls(**contact_kwargs),
        terrain=terrain_cls(**terrain_kwargs),
    )
    cfg.validate()
    return cfg


@SOLVERS.register("peach")
class SolverPeach(Solver):
    """
    peach_featherstone quadruped solver (loaded lazily from ``newton_peach``).
    """

    fallback_observables = frozenset({BODY_QDD})

    def _load(self):
        try:
            import newton_peach  # noqa: PLC0415
        except ImportError as exc:
            raise ImportError(
                "solver.type 'peach' requires the newton_peach package to be installed"
            ) from exc
        return newton_peach

    def solver_type(self) -> type:
        """
        Loads ``newton_peach.SolverPeach`` lazily and wraps it with fallback observables.
        """
        self.solver_cls = self._load().SolverPeach
        return super().solver_type()

    def create(self, model: newton.Model) -> newton.solvers.SolverBase:
        """
        Builds ``SolverPeach`` from the YAML ``solver.peach`` configuration block.
        """
        _check_versions()
        np_mod = self._load()
        cfg = _build_config(self.args, np_mod.SolverPeachConfig, np_mod.ContactConfig, np_mod.TerrainConfig)
        return self.solver_type()(model, config=cfg)

    def create_contacts(self, solver: newton.solvers.SolverBase) -> newton.Contacts:
        """
        Returns the fixed-slot Contacts container owned by ``SolverPeach``.
        """
        contacts = getattr(solver, "contacts", None)
        if contacts is None:
            raise RuntimeError("SolverPeach did not allocate its contacts container")
        return contacts

    @property
    def reports_contact_forces(self) -> bool:
        """
        True; ``SolverPeach`` writes sphere contact forces via the ``CONTACT_F`` observable.
        """
        return True

    @property
    def supports_lazy_drives(self) -> bool:
        """
        True; ``SolverPeach`` reads ``joint_target_ke``/``joint_target_kd`` on every step.
        """
        return True

    @property
    def uses_collision_pipeline(self) -> bool:
        """
        False; contacts are evaluated directly against the distance field.
        """
        return False
