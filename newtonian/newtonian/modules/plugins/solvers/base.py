
from __future__ import annotations

from typing import Any

import newton
import warp as wp

from newtonian.modules.registry import Registry


SOLVERS: Registry = Registry("solver")

BODY_QDD = newton.solvers.SolverBase.ObservableKind.BODY_QDD
CONTACT_F = newton.solvers.SolverBase.ObservableKind.CONTACT_F


@wp.kernel
def _estimate_body_qdd(
    body_qd_prev: wp.array[wp.spatial_vector],
    body_qd_next: wp.array[wp.spatial_vector],
    inv_dt: float,
    body_qdd: wp.array[wp.spatial_vector],
):
    """
    Writes the finite-difference body accelerations into 'body_qdd'.
    """
    tid = wp.tid()
    body_qdd[tid] = (body_qd_next[tid] - body_qd_prev[tid]) * inv_dt



# --- Solver Plugins -------------------------------------------------------------


class Solver:
    """
    Plugin for building and using one Newton solver type.
    """
    solver_cls: type
    fallback_observables: frozenset[str] = frozenset()

    def __init__(self, args: dict[str, Any]) -> None:
        """
        Stores the arguments for the Newton solver.
        """
        self.args = args

    def before_build(self, builder: newton.ModelBuilder) -> None:
        """
        Called on the scene builder before any assets are loaded.
        """

    def before_finalize(self, builder: newton.ModelBuilder) -> None:
        """
        Called on the scene builder before finalize.
        """

    def create(self, model: newton.Model) -> newton.solvers.SolverBase:
        """
        Returns the Newton solver for 'model'.
        """
        return self.solver_type()(model, **self.args)

    def solver_type(self) -> type:
        """
        Returns 'solver_cls', extended to fill the 'fallback_observables' that it does not support.
        """
        missing = self.fallback_observables - self.solver_cls.SUPPORTED_OBSERVABLES
        if not missing:
            return self.solver_cls
        plugin = self

        class Extended(self.solver_cls):
            SUPPORTED_OBSERVABLES = self.solver_cls.SUPPORTED_OBSERVABLES | missing

            def step(self, state_in, state_out, control, contacts, dt, *, observables=None):
                native = None
                body_qd_prev = None
                if observables is not None:
                    self.validate_observables(observables, contacts)
                    native = self.__dict__.setdefault("_native_observables", {}).get(id(observables))
                    if native is None:
                        native = observables.select(observables.kinds - missing)
                        self._native_observables[id(observables)] = native
                    if BODY_QDD in missing and observables.is_requested(BODY_QDD):
                        body_qd_prev = self.__dict__.get("_body_qd_prev")
                        if body_qd_prev is None:
                            body_qd_prev = self._body_qd_prev = wp.empty_like(state_in.body_qd)
                        wp.copy(dest=body_qd_prev, src=state_in.body_qd)
                super().step(state_in, state_out, control, contacts, dt, observables=native)
                if observables is not None:
                    plugin.fill_observables(solver=self, body_qd_prev=body_qd_prev, state_out=state_out, contacts=contacts, dt=dt, observables=observables)

        Extended.__name__ = Extended.__qualname__ = self.solver_cls.__name__
        return Extended

    def fill_observables(self, solver: newton.solvers.SolverBase, body_qd_prev: wp.array | None, state_out: newton.State, contacts: newton.Contacts | None, dt: float, observables: newton.solvers.SolverBase.Observables) -> None:
        """
        Writes the requested 'fallback_observables' after each step.
        'body_qd_prev' is a copy of the body velocities before the step, because some solvers, such as XPBD, write into 'state_in'.
        """
        if body_qd_prev is not None:
            wp.launch(kernel=_estimate_body_qdd, dim=solver.model.body_count, inputs=[body_qd_prev, state_out.body_qd, 1.0 / dt], outputs=[observables.body_qdd], device=solver.model.device)

    @property
    def reports_contact_forces(self) -> bool:
        """
        True if the solver can give contact forces.
        False otherwise.
        """
        return False

    @property
    def reports_actuator_forces(self) -> bool:
        """
        True if the solver can give actuator forces.
        False otherwise.
        """
        return False

    @property
    def supports_lazy_drives(self) -> bool:
        """
        True if the solver can change drive gains at runtime.
        False otherwise.
        """
        return True

    def create_contacts(self, solver: newton.solvers.SolverBase) -> newton.Contacts:
        """
        Returns the Contacts container used when 'uses_collision_pipeline' is false.
        """
        return newton.Contacts(rigid_contact_max=solver.get_max_contact_count(), soft_contact_max=0)

    @property
    def uses_collision_pipeline(self) -> bool:
        """
        True if contacts come from Newton's collision pipeline ;
        False if the solver must compute its own contacts.
        """
        return True
