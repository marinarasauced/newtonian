
from __future__ import annotations

import newton

from newtonian.modules.plugins.solvers.base import BODY_QDD, SOLVERS, Solver


@SOLVERS.register("xpbd")
class SolverXPBD(Solver):
    """
    Newton XPBD solver.
    """
    solver_cls = newton.solvers.SolverXPBD
    fallback_observables = frozenset({BODY_QDD})

    @property
    def reports_contact_forces(self) -> bool:
        """
        True; XPBD gives contact forces.
        """
        return True
