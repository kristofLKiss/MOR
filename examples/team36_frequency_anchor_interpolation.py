"""Two nonlinear frequency anchors at an identical TEAM36 temperature field.

Each CLN is evaluated at the held-out query frequency BEFORE field blending.
Shared-mesh cross Gram matrices give the physical loss of the blended field.
This is response interpolation, not a new combined Cauer circuit or error bound.
"""
if __package__:
    from . import team36_support as common
else:
    import team36_support as common
solve, freeze, output, timed, errors, source_grams = (
    common.solve, common.freeze, common.output, common.timed, common.errors, common.source_grams)
from pathlib import Path
from time import perf_counter
import argparse
import contextlib
import json
import numpy as np
from scipy.sparse.linalg import splu
from skfem import Basis
from scikit_femm.post.scalar import volume_weights

OUT=common.ROOT/'results/team36_frequency_anchor_interpolation'


def interpolation_weights(frequency, anchors=(1000.,2000.)):
    low,high=anchors
    if not np.isfinite(frequency) or not low<high or not low<=frequency<=high:
        raise ValueError('Ordered anchors and an in-range frequency required')
    weight=(frequency-low)/(high-low)
    return np.array([1-weight,weight])


def heat_from_coordinates(H,c,frequency):
    return (2*np.pi*frequency)**2*np.einsum('i,eij,j->e',c.conj(),H,c,optimize=False).real


def cache_coordinates(weights):
    """For real columns Re(A0), Im(A0), Re(A1), Im(A1)."""
    return np.array([weights[0],1j*weights[0],weights[1],1j*weights[1]])


def cln_coordinates(models,frequency,current,weights):
    w=2*np.pi*frequency
    return np.concatenate([weight*np.linalg.solve(m.K+1j*w*m.M,m.B*current)
        for weight,m in zip(weights,models)])


def field_error(basis,weights,cells,a,reference):
    delta=np.asarray(basis.interpolate(a-reference));ref=np.asarray(basis.interpolate(reference))
    def norm_ratio(indices):
        return float(np.sqrt(np.sum(weights[indices]*abs(delta[indices])**2)/
                             np.sum(weights[indices]*abs(ref[indices])**2)))
    return dict(full_domain=norm_ratio(slice(None)),billet=norm_ratio(cells))


def run_state(out,time,reference):
    RUN=reference
    folder=out/f'state_{time:g}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'report.json').exists():print('SKIP',time,flush=True);return
    start=perf_counter();base,source=common.native();source_hash=common.sha(source)
    ledger=json.loads((RUN/'ledger.json').read_text())['rows']
    step=next(r['step'] for r in ledger if r['time_s']==time)
    statepath=RUN/f'state_{step:04d}.npz';state_hash=common.sha(statepath)
    setup,T,seed=common.restore(base,RUN,step,folder/'restore')
    p=setup.params;anchor_frequencies=(1000.,2000.);query=1500.
    weights=interpolation_weights(query,anchor_frequencies)
    anchors={};anchor_reports=[]
    basis=Basis(setup.em.skmesh,setup.em.elemtype)
    field_weights=volume_weights(basis,'axi')
    volumes=volume_weights(Basis(setup.heat.skmesh,setup.heat.elemtype),'axi').sum(axis=1)
    with (folder/'solves.log').open('w',encoding='utf-8') as log:
        for frequency in (2000.,1000.):
            with contextlib.redirect_stdout(log):
                (a,nr),ft=timed(lambda:solve(base,setup,T,seed,frequency,base.RecycledLUSolver()))
                (q,power,transfer),qt=timed(lambda:output(base,setup,a,frequency))
            op,ot=timed(lambda:freeze(setup,a,frequency))
            model,bt=timed(lambda:common.build_shifted_cln(op,6,shift_hz=2000.,first_stages=2))
            if model.K.shape!=(6,6):raise ArithmeticError('Expected six retained modes')
            ar=np.zeros_like(a);ar[op.free_dofs]=model.response(frequency,p.current_rms_a)[2]
            qr,_,_=output(base,setup,ar,frequency)
            anchors[frequency]=dict(a=a,q=q,op=op,model=model)
            anchor_reports.append(dict(frequency_hz=frequency,nonlinear=nr,solve=ft,
                source=qt,export=ot,cln_build=bt,own_anchor_error=errors(qr,q,volumes)))
            print('ANCHOR',time,frequency,ft['median_s'],flush=True)
        low,high=(anchors[f] for f in anchor_frequencies)
        op=low['op'];models=[low['model'],high['model']]
        assert np.array_equal(op.free_dofs,high['op'].free_dofs)
        assert np.array_equal(op.B,high['op'].B)
        mass_delta=op.M-high['op'].M
        mass_difference=float(np.linalg.norm(mass_delta.data)/max(np.linalg.norm(op.M.data),1e-300))
        assert mass_difference<1e-12
        joint_basis=np.column_stack([m.basis for m in models])
        H,ht=timed(lambda:source_grams(base,setup,op,joint_basis))
        cached_basis=np.column_stack([low['a'].real,low['a'].imag,high['a'].real,high['a'].imag])[op.free_dofs]
        Hc,hct=timed(lambda:source_grams(base,setup,op,cached_basis))
        # All surrogate data are fixed before the held-out solve is performed.
        with contextlib.redirect_stdout(log):
            (reference,nr),reference_timing=timed(lambda:solve(base,setup,T,high['a'],query,base.RecycledLUSolver()))
            (qref,pref,_),reference_output=timed(lambda:output(base,setup,reference,query))
        def lift(free):
            full=np.zeros(op.full_dof_count,complex);full[op.free_dofs]=free;return full
        def online_cln():
            c=cln_coordinates(models,query,p.current_rms_a,weights)
            return c,heat_from_coordinates(H,c,query)
        (c,q),online=timed(online_cln,100)
        a,recovery=timed(lambda:lift(joint_basis@c),100)
        predictions=[dict(method='two_cln_field_interpolation',a=a,q=q,online=online,recovery=recovery)]
        for k,f in enumerate(anchor_frequencies):
            def single():
                m=models[k];xs=np.linalg.solve(m.K+2j*np.pi*query*m.M,m.B*p.current_rms_a)
                cs=np.zeros(12,complex);cs[k*6:(k+1)*6]=xs
                return cs,heat_from_coordinates(H[:,k*6:(k+1)*6,k*6:(k+1)*6],xs,query)
            (cs,qs),st=timed(single,30)
            predictions.append(dict(method=f'single_cln_{f:g}',a=lift(joint_basis@cs),q=qs,online=st))
        def online_cache():
            cc=cache_coordinates(weights)
            return cc,heat_from_coordinates(Hc,cc,query)
        (cc,qc),ct=timed(online_cache,100)
        ac,crt=timed(lambda:lift(cached_basis@cc),100)
        predictions.append(dict(method='fem_cache_field_interpolation',a=ac,q=qc,online=ct,recovery=crt))
        qlinear,qlt=timed(lambda:weights[0]*low['q']+weights[1]*high['q'],100)
        predictions.append(dict(method='fem_cache_source_interpolation',q=qlinear,online=qlt,
            note='Direct q interpolation is a competitive baseline but does not equal physical q of interpolated A'))
        frozen_fields=[];frozen_times=[]
        for endpoint in (low,high):
            o=endpoint['op']
            def direct():
                return splu((o.K+2j*np.pi*query*o.M).tocsc()).solve((o.B[:,0]*p.current_rms_a).astype(complex))
            af,dt=timed(direct);frozen_fields.append(lift(af));frozen_times.append(dt)
        exact_blend=weights[0]*frozen_fields[0]+weights[1]*frozen_fields[1]
        qexact,_,_=output(base,setup,exact_blend,query)
        predictions.append(dict(method='two_full_frozen_field_interpolation',a=exact_blend,q=qexact,
            note='Separates response-blending error from CLN truncation; full sparse direct solves'))
        result=[];saved=dict(temperature=T,reference_a=reference,reference_q=qref,volumes=volumes,
            anchor_low_a=low['a'],anchor_high_a=high['a'],anchor_low_q=low['q'],anchor_high_q=high['q'],
            em_p=setup.em.skmesh.p,em_t=setup.em.skmesh.t,heat_p=setup.heat.skmesh.p,heat_t=setup.heat.skmesh.t)
        for prediction in predictions:
            name=prediction['method'];q=prediction.pop('q');a=prediction.pop('a',None)
            prediction['errors']=errors(q,qref,volumes)
            prediction['power_W']=float(2*volumes@q)
            if a is not None:
                qphysical,physical_power,_=output(base,setup,a,query)
                consistency=errors(q,qphysical,volumes)['source_L2']
                if consistency>1e-10:raise ArithmeticError('Cross terms or conservative output mismatch')
                prediction['contraction_check']=consistency
                prediction['field_error']=field_error(basis,field_weights,setup.em_cells,a,reference)
                voltage=2j*np.pi*query*(op.B[:,0]@a[op.free_dofs])
                port_power=float(np.real(p.current_rms_a*voltage))
                prediction['port_vs_physical_power_signed']=port_power/physical_power-1
                saved[name+'_a']=a
            if name=='two_cln_field_interpolation':prediction['versus_full_frozen_blend']=errors(q,qexact,volumes)
            saved[name+'_q']=q;result.append(prediction)
        report=dict(time_s=time,step=step,anchor_frequencies_hz=anchor_frequencies,query_hz=query,
            weights=weights.tolist(),current_Arms=p.current_rms_a,order_per_anchor=6,
            construction_shift_hz=2000.,anchors=anchor_reports,joint_output_build=ht,cache_output_build=hct,
            reference_solve=reference_timing,reference_output=reference_output,reference_report=nr,
            frozen_direct_times=frozen_times,rows=result,free_dofs=len(op.free_dofs),
            output_dimensions=list(H.shape),cache_output_dimensions=list(Hc.shape),
            shared_mass_relative_difference=mass_difference,wall_s=perf_counter()-start,
            source_sha256=source_hash,snapshot_sha256=state_hash,
            source_unchanged=common.sha(source)==source_hash,snapshot_unchanged=common.sha(statepath)==state_hash,
            scope='Fixed temperature, fixed mesh, same current phase/gauge. Held-out frequency never trains or tunes models. Linear-frequency weights. No thermal integration, mesh convergence or passive interpolated-network claim.')
        np.savez_compressed(folder/'fields.npz',**saved)
        common.write_json(folder/'report.json',report)
        print('COMPLETE',time,[(r['method'],r['errors']) for r in result],flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--times',type=float,nargs='+',default=[0.,22.5])
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--reference',type=Path,required=True,help='Locally generated TEAM36 trajectory directory')
    parser.add_argument('--fem-example',type=Path,required=True)
    args=parser.parse_args();out=common.output_directory(args.output)
    common.configure(args.fem_example)
    if not out.is_relative_to(common.ROOT):raise ValueError('MOR output required')
    for time in args.times:run_state(out,time,args.reference.resolve())


if __name__=='__main__':main()
