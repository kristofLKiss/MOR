"""Experimental thermal coverage using anchor-relative Curie-front motion.

This is a reuse heuristic, not a bound on electromagnetic output error.
The caller supplies a cached sparse temperature sampling operator.
"""
import numpy as np


def front_positions(radial, temperatures, curie_K=1043.15):
    """One cold-core/hot-shell front per axial trace; NaN for hot islands.

    Fully cold/hot traces have penetration endpoints R/0 respectively.
    Crossings are linearly interpolated between radial temperature samples.
    """
    r=np.asarray(radial);t=np.asarray(temperatures)
    if t.ndim!=2 or t.shape[1]!=len(r) or np.any(np.diff(r)<=0):
        raise ValueError('Increasing radial samples and aligned trace matrix required')
    hot=t>=curie_K
    result=np.full(len(t),np.nan)
    for k,row in enumerate(hot):
        if not np.all(np.isfinite(t[k])):continue
        if not np.any(row):result[k]=r[-1]
        elif np.all(row):result[k]=r[0]
        else:
            changes=np.flatnonzero(row[1:]!=row[:-1])
            if len(changes)==1 and not row[0] and row[-1]:
                j=changes[0]
                result[k]=r[j]+(curie_K-t[k,j])*(r[j+1]-r[j])/(t[k,j+1]-t[k,j])
    return result


def front_distance(current, anchor, axial):
    difference=np.abs(np.asarray(current)-anchor)
    if not np.all(np.isfinite(difference)):
        return dict(front_mean_m=None,front_max_m=None,front_valid=False)
    mean=float(np.trapezoid(difference,axial)/(axial[-1]-axial[0]))
    return dict(front_mean_m=mean,front_max_m=float(difference.max()),front_valid=True)




def equidistant_temperature_samples(radius, length, nr=16, nz=16):
    """Boundary-inclusive tensor points and normalized axisymmetric volumes."""
    if radius<=0 or length<=0 or nr<2 or nz<2:
        raise ValueError('Positive dimensions and at least two samples per direction required')
    r=np.linspace(0,radius,nr);z=np.linspace(0,length,nz)
    rr,zz=np.meshgrid(r,z)
    rb=np.r_[0,(r[:-1]+r[1:])/2,radius]
    zb=np.r_[0,(z[:-1]+z[1:])/2,length]
    weights=np.outer(np.diff(zb),np.diff(rb**2)).ravel()
    return np.array([rr.ravel(),zz.ravel()]),weights/weights.sum()


class SampledFrontCoverage:
    """POD-free thermal reuse heuristic; front sampling remains independent.

    Anchor data are sampled temperatures and front locations. No trained
    basis, decoder or reconstruction-error gate enters the decision.
    """
    def __init__(self, temperature_sampler, weights, front_sampler, radial, axial,
                 *, mean_m=.00025, maximum_m=.0008, support_K=20.,
                 maximum_K=50., curie_K=1043.15):
        self.temperature_sampler=temperature_sampler
        self.weights=np.asarray(weights,dtype=float).copy()
        if (self.weights.shape!=(temperature_sampler.shape[0],) or
            np.any(self.weights<=0) or not np.all(np.isfinite(self.weights))):
            raise ValueError('Positive finite weights aligned with temperature samples required')
        self.weights/=self.weights.sum()
        if temperature_sampler.shape[1]!=front_sampler.shape[1]:
            raise ValueError('Temperature and front sampling must use the same thermal field')
        if not all(np.isfinite(v) and v>=0 for v in (mean_m,maximum_m,support_K,maximum_K)):
            raise ValueError('Finite nonnegative coverage limits required')
        self.front_sampler=front_sampler;self.radial=radial;self.axial=axial
        self.mean_m=mean_m;self.maximum_m=maximum_m;self.support_K=support_K
        self.maximum_K=maximum_K;self.curie_K=curie_K;self.anchors=[]

    def _values(self,t):
        t=np.asarray(t,dtype=float)
        if t.shape!=(self.temperature_sampler.shape[1],) or not np.all(np.isfinite(t)):
            raise ValueError('Finite aligned thermal coefficients required')
        return self.temperature_sampler@t

    def _front(self,t):
        return front_positions(self.radial,
            (self.front_sampler@t).reshape(len(self.axial),len(self.radial)),self.curie_K)

    def describe(self,t):return (self._values(t),self._front(t))

    def add(self,t):self.anchors.append(self.describe(np.asarray(t,dtype=float).copy()))

    def query(self,t,anchors=None):
        entries=self.anchors if anchors is None else anchors
        if not entries:return None,dict(reason='empty_library')
        values=self._values(t);delta=np.asarray([a[0] for a in entries])-values
        distances=np.sqrt(np.einsum('ij,j,ij->i',delta,self.weights,delta,optimize=False))
        i=int(np.argmin(distances));maximum=float(np.max(abs(delta[i])))
        diagnostic=dict(temperature_rms_K=float(distances[i]),sample_max_error_K=maximum,
                        temperature_samples=len(values))
        reason=('thermal_support' if distances[i]>self.support_K else
                'thermal_shape' if maximum>self.maximum_K else None)
        if reason:return None,dict(reason=reason,**diagnostic)
        motion=front_distance(self._front(t),entries[i][1],self.axial)
        reason=('front_topology' if not motion['front_valid'] else
                'front_mean' if motion['front_mean_m']>self.mean_m else
                'front_max' if motion['front_max_m']>self.maximum_m else 'covered')
        return (i if reason=='covered' else None),dict(reason=reason,**diagnostic,**motion)
