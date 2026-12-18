"""Independent Fig. 3 circuit oracle for PX19, single impressed-current port.

Kuriyama et al., TMAG 2019, DOI 10.1109/TMAG.2019.2900766,
p.2 Fig.1/3 and (9)-(17), s0=0, one real positive shift s1.
Research reference, not a replacement public API. The production descriptor
builder is deliberately not imported. Circuit matrices are stamped only from
scalar component values; FE projection is used only by external checks.
"""
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from scipy.sparse.linalg import splu


@dataclass
class PublishedShiftedCircuit:
    inductances: np.ndarray
    conductances: np.ndarray
    edge_shifts: np.ndarray
    transition: int
    inverse_extra_inductance: float
    magnetic_fields: np.ndarray
    diagnostics: dict

    def stamp(self, *, termination='last_resistor', include_auxiliary=True):
        """KCL in node flux phi=int(v dt), including signed auxiliary L's.

        Shunts L_k, links R_k || (-R_k/s_k), extra transition shunt L*.
        With last_resistor the final link connects the last node to ground;
        with last_inductor that entire final link is omitted. At s_k=0 the
        parallel inductance is infinite (absent). No physical matrix used.
        """
        if termination not in ('last_resistor','last_inductor'):
            raise ValueError('Unknown circuit termination')
        n=len(self.inductances)
        g=self.conductances.copy()
        if termination=='last_inductor':g[-1]=0.
        F=np.diag(1/self.inductances)
        G=np.zeros((n,n))
        for k in range(n):
            edge=np.zeros(n);edge[k]=1.
            if k+1<n:edge[k+1]=-1.
            G+=g[k]*np.outer(edge,edge)
            if include_auxiliary:
                F-=self.edge_shifts[k]*g[k]*np.outer(edge,edge)
        if include_auxiliary and self.transition<n:
            F[self.transition,self.transition]+=self.inverse_extra_inductance
        return F,G

    @property
    def flux_field_map(self):
        # Eq.(16): branch inductor current i_k=phi_k/L_k.
        return self.magnetic_fields/self.inductances[None,:]

    def response(self, frequency, current=1., **options):
        F,G=self.stamp(**options);s=2j*np.pi*frequency
        load=np.zeros(len(F),complex);load[0]=current
        phi=np.linalg.solve(F+s*G,load)
        voltage=s*phi
        drop=voltage.copy();drop[:-1]-=voltage[1:]
        g=self.conductances.copy()
        if options.get('termination')=='last_inductor':g[-1]=0.
        # Resistor losses directly from branch voltages, not an FE form.
        power=float(np.sum(g*abs(drop)**2))
        field=self.flux_field_map@phi
        return voltage[0]/current,power,field,phi

    def simulate(self,times,currents):
        """Zero-state backward Euler on the stamped circuit, last-R tail."""
        F,G=self.stamp();phi=np.zeros((len(times),len(F)))
        port=np.eye(len(F))[:,0]
        for k,dt in enumerate(np.diff(times),1):
            phi[k]=np.linalg.solve(F+G/dt,port*currents[k]+G@phi[k-1]/dt)
        v=np.diff(phi,axis=0)/np.diff(times)[:,None]
        drops=v.copy();drops[:,:-1]-=v[:,1:]
        power=(drops**2)@self.conductances
        return dict(phi=phi,field=phi@self.flux_field_map.T,
                    voltage=v[:,0],power=power)


def build_published_circuit(operators,stages,*,shift_hz,first_stages=2):
    """Independent literal field recurrence + component values of Fig.3.

    No Gram-Schmidt: preserve the published raw coordinates and expose their
    floating-point loss of orthogonality if high order becomes ill-conditioned.
    The final electric mode is computed for matched last-resistor termination.
    """
    if stages<1 or not 1<=first_stages<=stages or shift_hz<0:
        raise ValueError('Invalid expansion schedule')
    if operators.B.shape[1]!=1:raise ValueError('Single current port required')
    start=perf_counter();K,M,b=operators.K,operators.M,operators.B[:,0]
    s1=2*np.pi*shift_hz;shifted=K;lu=splu(K.tocsc())
    a=lu.solve(b);e=np.zeros_like(a)
    raw=[];fields=[];ells=[];gs=[];electric=[];p=None
    for k in range(stages):
        switching=k==first_stages and s1>0
        if k:
            if switching:
                shifted=K+s1*M;lu=splu(shifted.tocsc())
                a=lu.solve(K@a+M@e/gs[-1]) # (9)
            else:
                a=a+lu.solve(M@e/gs[-1]) # Fig.1, Step 3
        ell=float(a@(shifted@a)) # (11), or Fig.1
        if not np.isfinite(ell) or ell<=0:raise ArithmeticError('Magnetic norm breakdown')
        corrected=a.copy()
        if switching:
            p=np.array([-a@(K@old)/old_l for old,old_l in zip(raw,ells)]) # (13)
            corrected+=np.column_stack(raw)@p # (14)
        raw.append(a.copy());fields.append(corrected);ells.append(ell)
        e=e-corrected/ell # (10), or Fig.1
        g=float(e@(M@e)) # (12), next electric norm
        if not np.isfinite(g) or g<=0:raise ArithmeticError('Electric norm breakdown')
        gs.append(g);electric.append(e.copy())
    L=np.asarray(ells);G=np.asarray(gs);m=first_stages
    inverse_extra=0.
    if p is not None:
        # Reciprocal of (17); lambda_even=G, not R.
        inverse_extra=-s1*G[m-1]*(L[m]+p[-1]*L[m-1])/L[m]
    shifts=np.r_[np.zeros(m),np.full(stages-m,s1)]
    E=np.column_stack(electric)
    gram=E.T@(M@E)/np.sqrt(np.outer(G,G))
    return PublishedShiftedCircuit(L,G,shifts,m,float(inverse_extra),
        np.column_stack(fields),dict(source='PX19 p.2 Fig.3, equations (9)-(17)',
            build_seconds=perf_counter()-start,first_stages=m,stages=stages,
            shift_hz=shift_hz,electric_orthogonality_defect=float(np.max(abs(gram-np.eye(stages)))),
            transition_p=None if p is None else p.tolist(),
            termination='last resistor with its parallel shifted inductor'))
