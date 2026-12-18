"""Experimental causal economic gate for an already checked reuse domain.

Coverage is supplied by the caller. A forecast is not an EM error bound.
Missing coverage always requires FOM; it does not automatically request CLN.
"""
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class ReuseEconomics:
    build_seconds: float
    online_seconds: float
    safety_factor: float = 1.5

    def __post_init__(self):
        if (not all(math.isfinite(x) for x in (self.build_seconds,self.online_seconds,self.safety_factor))
            or min(self.build_seconds,self.online_seconds)<0 or self.safety_factor<1):
            raise ValueError('Finite nonnegative costs and safety factor >= 1 required')

    def promote(self, predicted_reuses, full_order_seconds):
        """The current FOM solve is already paid; only FUTURE reuses save work."""
        if (not isinstance(predicted_reuses,(int,np.integer)) or predicted_reuses<0
            or not math.isfinite(full_order_seconds) or full_order_seconds<0):
            raise ValueError('Nonnegative integer reuse count and finite FOM cost required')
        saving=max(0.,full_order_seconds-self.online_seconds)
        expected=predicted_reuses*saving
        required=self.safety_factor*self.build_seconds
        decision=predicted_reuses>0 and saving>0 and expected>=required
        return dict(build=bool(decision),predicted_reuses=int(predicted_reuses),
            full_order_seconds=float(full_order_seconds),build_seconds=self.build_seconds,
            online_seconds=self.online_seconds,predicted_saved_seconds=float(expected),
            required_saved_seconds=float(required),
            reason='forecast_pays' if decision else 'forecast_does_not_pay')


def forecast_reuses(temperature, history, next_intervals, covered, *, max_steps=16):
    """Require every recent constant-velocity forecast to stay in coverage.

    history contains (elapsed interval, temperature increment) for already
    observed steps, newest last. Known future time-step sizes are allowed;
    future temperatures/outputs are not. No actual output is extrapolated.
    """
    current=np.asarray(temperature,dtype=float)
    if not history:return 0
    velocities=[]
    for dt,increment in history[-3:]:
        increment=np.asarray(increment,dtype=float)
        if dt<=0 or not math.isfinite(dt) or increment.shape!=current.shape or not np.all(np.isfinite(increment)):
            raise ValueError('Finite aligned past increments and positive time intervals required')
        velocities.append(increment/dt)
    elapsed=0.; count=0
    for dt in list(next_intervals)[:max_steps]:
        if not math.isfinite(dt) or dt<=0:raise ValueError('Positive future time intervals required')
        elapsed+=dt
        if not all(covered(current+elapsed*v) for v in velocities):break
        count+=1
    return count


class MeshAwareCosts:
    """Measured component costs for fixed-order CLNs; scaling is heuristic.

    Network/output work stays fixed on a fixed thermal grid. Build, recovery
    and interpolation samples are scaled by EM DOFs. A newly built anchor
    starts on the current mesh; after a predicted remesh its interpolation
    cost remains active on subsequent reuses. No material-specific regions.
    """
    components = ('build', 'network', 'recovery', 'interpolation')

    def __init__(self, samples=None):
        self.samples = {name: [] for name in self.components}
        for name, values in (samples or {}).items():
            for value in values:
                self.observe(name, value, 1)

    def observe(self, component, seconds, dofs):
        if component not in self.components:
            raise ValueError('Unknown cost component')
        if not math.isfinite(seconds) or seconds < 0 or dofs <= 0 or not math.isfinite(dofs):
            raise ValueError('Finite nonnegative timing and positive DOFs required')
        unit_cost = seconds if component == 'network' else seconds / dofs
        self.samples[component] = (self.samples[component] + [float(unit_cost)])[-3:]

    def estimate(self, dofs, predicted_reuses, mesh_changes):
        if dofs <= 0 or not math.isfinite(dofs):
            raise ValueError('Positive finite DOFs required')
        if not isinstance(predicted_reuses, (int, np.integer)) or predicted_reuses < 0:
            raise ValueError('Nonnegative integer reuse count required')
        if any(not values for values in self.samples.values()):
            raise ValueError('Measure or explicitly seed every component before estimating')
        changes = list(mesh_changes)[-8:]
        if any(x not in (False, True) for x in changes):
            raise ValueError('Mesh-change history must contain booleans')
        probability = float(np.mean(changes)) if changes else 0.
        # A remesh invalidates this anchor mesh for every later predicted reuse.
        crossed = float(np.mean([1-(1-probability)**k
                                 for k in range(1, predicted_reuses+1)])) if predicted_reuses else 0.
        parts = {name: float(np.median(values)) * (1 if name == 'network' else dofs)
                 for name, values in self.samples.items()}
        return dict(build_seconds=parts['build'],
                    online_seconds=parts['network']+parts['recovery']+crossed*parts['interpolation'],
                    components_s=parts, remesh_probability=probability,
                    expected_cross_mesh_fraction=crossed,
                    source='recent component timings; linear DOF scaling and remesh hazard are heuristic')
