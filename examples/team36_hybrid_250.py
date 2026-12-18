"""Native TEAM36 adaptive transient with economically selected CLN or FEM cache.

All FEM, heat, meshing, interpolation and source-transfer operations use the
read-only native example. This MOR coordinator adds reuse, accounting and
restart state. Native mesh prediction uses the recovered CLN field on reuse;
its reconstruction/interpolation cost is included. No reference trajectory
temperature or source is used to advance this calculation.
"""
if __package__:
    from . import team36_support as common
else:
    import team36_support as common
source_grams = common.source_grams
from scikit_femm_mor.hybrid_policy import ReuseEconomics, forecast_reuses, MeshAwareCosts
from scikit_femm_mor.front_reuse import SampledFrontCoverage, equidistant_temperature_samples
from scikit_femm.mesh.layered import LayeredQuadGrid
from dataclasses import asdict, replace
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter
import argparse
import contextlib
import json
import numpy as np
from skfem import Basis, MeshQuad
from scikit_femm.post.scalar import volume_weights

SETTINGS = dict(support_K=20., maximum_K=50., mean_m=.00025, maximum_m=.0008)


def atomic_npz(path, **arrays):
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def saved_plan(base, data, p):
    return base.CurieMeshPlan(base.saved_seed_regions(data, p), None, None,
        'accepted restart', tuple(data['row_z']),
        tuple(tuple(v) for v in data['row_r']), tuple(data['local_z']),
        tuple(tuple(v) for v in json.loads(str(data['local_r']))))


def seed_recovery_costs(base, setup, field, costs, *, cache=False):
    """One measured bootstrap; synthetic rank6 recovery, native interpolation.

    The interpolation probe uses identical source/target geometry. It times
    the native mapping machinery, not a physical mesh change; later actual
    cross-mesh measurements replace it. No solution or material is changed.
    """
    n=len(field)
    basis=np.zeros((n,6));coefficients=np.ones(6,dtype=complex)
    for _ in range(3):
        tick=perf_counter()
        if cache:field.copy()
        else:basis@coefficients
        costs.observe('recovery',perf_counter()-tick,n)
    tick=perf_counter()
    base.magnetic_seed(setup,field,Basis(setup.em.skmesh,setup.em.elemtype))
    costs.observe('interpolation',perf_counter()-tick,n)


def cache_payload(setup, temperature, field, source, mesh_hash):
    """Independent full-order snapshot; q is already on the fixed heat grid."""
    return dict(field=field.copy(),q=source.copy(),temperature=temperature.copy(),
        full_dofs=len(field),em_p=setup.em.skmesh.p.copy(),
        em_t=setup.em.skmesh.t.copy(),em_cells=setup.em_cells.copy(),mesh_hash=mesh_hash)


def load_anchor(path, parameters, element):
    with np.load(path) as data:
        model={key:data[key].copy() for key in data.files}
    # MOR-owned geometry view; no dependency object is modified.
    mesh=MeshQuad(model['em_p'],model['em_t'])
    model['view']=SimpleNamespace(params=parameters,em_cells=model['em_cells'],
        em=SimpleNamespace(skmesh=mesh,elemtype=element))
    return model


def run(args):
    base, source = common.native()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    p, controls = base.mesh_configuration('lean')
    times = base.publication_times(args.end)
    settings=dict(SETTINGS,mean_m=args.front_mean_mm/1000,maximum_m=args.front_max_mm/1000)
    config = dict(parameters=asdict(p), controls=asdict(controls), times=times.tolist(),
        mode=args.mode, settings=settings, stages=6, first_stages=2,
        shift_hz=2000., economics_safety=1.5, front_radial_samples=601,
        front_axial_samples=201, coverage_policy='sampled_anchor_front_v1',
        error_5pct='informational_only_including_build_anchor',
        native_source=str(source), native_sha256=common.sha(source),
        phasors='RMS exp(+j omega t)',
        heat_grid='native fixed Q2 60x100',
        mesh_field='current FEM field or interpolated CLN reconstructed field',
        source_on_build_step='already computed FOM source',
        validation='independent post-run audits; no oracle decisions')
    config['economics_model']='component_costs_mesh_hazard_v2'
    is_cache=args.mode=='cache'
    prefix='cache' if is_cache else 'cln'
    if is_cache:
        config.update(stages=None,first_stages=None,shift_hz=None,
            mesh_field='current FEM field or interpolated cached FEM field',
            cache_content='full complex A and fixed-thermal-grid q; no excitation change',
            cost_bootstrap='measured snapshot save/load, source copy and native interpolation; charged to wall time')
    config['temperature_sampling']=dict(radial=args.temperature_radial_samples,
        axial=args.temperature_axial_samples,interpolation='native Q2',
        weights='normalized axisymmetric control volumes around equidistant boundary-inclusive samples')
    costs=MeshAwareCosts()
    prior_build=online_estimate=0.
    if args.mode=='hybrid':
        if args.cost_calibration is None:
            raise ValueError('Hybrid mode requires --cost-calibration from team36_calibration.py')
        config['cost_calibration_sha256']=common.sha(args.cost_calibration)
        prior = json.loads(args.cost_calibration.read_text())
        prior_build = prior['assembly']['median_s']+sum(
            prior['standalone_builds']['6'][k]['median_s'] for k in ('build','outputs'))
        online_estimate = next(r for r in prior['rows'] if r['method']=='two_point' and r['order']==6)['online']['median_s']
        costs.observe('build',prior_build,prior['full_dofs'])
        costs.observe('network',online_estimate,1)
    started = perf_counter()
    rows=[]; events=[]; model_steps=[]; anchors=[]; history=[]; fom_costs=[]; reuse_costs=[]
    energy=0.; elapsed=0.; first=0; q=None
    em_linear=base.RecycledLUSolver(); heat_linear=base.RecycledLUSolver()
    carried=dict(heat_s=0., mesh_plan_s=0., remesh_s=0., balance_relative=0., heat_residual=0.)
    if args.resume:
        old=json.loads((out/'metadata.json').read_text())
        if old != config:
            raise ValueError('Resume configuration/source differs from checkpoint')
        with np.load(out/'checkpoint.npz') as data:
            first=int(data['step']); restart=json.loads(str(data['restart_data']))
            plan=saved_plan(base,data,p)
        setup,t,field=base.load_saved_state(out,first,state_path=out/'checkpoint.npz',
            mesh_directory=out/f'restart_mesh_{first:04d}')
        rows=restart['rows'];events=restart['events'];model_steps=restart['model_steps']
        energy=restart['energy_j'];elapsed=restart['elapsed_s']
        build_estimate=restart['build_estimate_s'];fom_costs=restart['fom_costs']
        reuse_costs=restart.get('reuse_costs',[])
        costs=MeshAwareCosts(restart['cost_samples'])
        if reuse_costs:online_estimate=float(np.median(reuse_costs))
        with np.load(out/f'aux_{first:04d}.npz') as data:
            q=data['q'].copy()
            history=list(zip(data['history_dt'].tolist(),data['history_dT'].copy()))
        for k in model_steps:
            with np.load(out/f'{prefix}_{k:04d}.npz') as data:anchors.append(data['temperature'].copy())
        seed=field
        print(f'RESUME accepted t={times[first]:g} s, anchors={len(anchors)}',flush=True)
    else:
        if (out/'metadata.json').exists():
            raise FileExistsError('Use --resume or a new MOR output directory')
        common.write_json(out/'metadata.json',config)
        native_policy=base.steel_mesh_policy(p,controls)
        plan=native_policy.initial_plan(p.initial_temperature_c)
        setup=base.build_team36(p,output_directory=out/'mesh_0000',
            mesh_policy=replace(native_policy,seed_regions=plan.seed_regions))
        t=np.full(Basis(setup.heat.skmesh,setup.heat.elemtype).N,p.initial_temperature_c+273.15)
        seed=None;field=None
        build_estimate=(0. if args.mode!='hybrid' else
            prior_build*Basis(setup.em.skmesh,setup.em.elemtype).N/prior['full_dofs'])
    fixed_hash=base._thermal_mesh_hash(setup)
    mesh_hash=base._fingerprint(setup)
    volumes=volume_weights(Basis(setup.heat.skmesh,setup.heat.elemtype),'axi').sum(axis=1)
    radial=np.linspace(0,p.radius_m,601)
    axial=np.linspace(float(setup.heat.skmesh.p[1].min()),float(setup.heat.skmesh.p[1].max()),201)
    rr,zz=np.meshgrid(radial,axial)
    thermal_grid=LayeredQuadGrid(Basis(setup.heat.skmesh,setup.heat.elemtype))
    sampler=thermal_grid.matrix(np.array([rr.ravel(),zz.ravel()]))
    points,weights=equidistant_temperature_samples(p.radius_m,p.half_length_m,
        args.temperature_radial_samples,args.temperature_axial_samples)
    coverage_policy=SampledFrontCoverage(thermal_grid.matrix(points),weights,
        sampler,radial,axial,curie_K=p.curie_c+273.15,**settings)
    for anchor in anchors:coverage_policy.add(anchor)

    @lru_cache(maxsize=2)
    def model_at(k):
        return load_anchor(out/f'{prefix}_{k:04d}.npz',p,setup.em.elemtype)

    for step in range(first,len(times)):
        if not (args.resume and step==first):
            state_start=perf_counter();tick=perf_counter()
            if args.mode=='native':choice=None;coverage=dict(reason='native_mode')
            else:choice,coverage=coverage_policy.query(t)
            decision_s=perf_counter()-tick
            fom_s=build_s=online_s=reconstruct_s=0.;econ=None;anchor_error=None
            economic_probe_s=load_s=recovery_s=interpolation_s=0.
            em_report={};selected=None
            if choice is not None:
                selected=model_steps[choice]
                tick=perf_counter();model=model_at(selected);load_s=perf_counter()-tick
                tick=perf_counter()
                w=2*np.pi*p.frequency_hz
                if is_cache:q=model['q'].copy()
                else:
                    x=np.linalg.solve(model['K']+1j*w*model['M'],model['b']*p.current_rms_a)
                    q=w*w*np.einsum('i,eij,j->e',x.conj(),model['H'],x,optimize=False).real
                power=float(2*volumes@q);online_s=perf_counter()-tick
                costs.observe('network',online_s,1)
                tick=perf_counter()
                if is_cache:recovered=model['field'].copy()
                else:
                    recovered=np.zeros(int(model['full_dofs']),dtype=complex)
                    recovered[model['free_dofs']]=model['basis']@x
                recovery_s=perf_counter()-tick
                costs.observe('recovery',recovery_s,int(model['full_dofs']))
                tick=perf_counter()
                field=(recovered if str(model['mesh_hash'])==mesh_hash else
                    base.magnetic_seed(model['view'],recovered,Basis(setup.em.skmesh,setup.em.elemtype)))
                if str(model['mesh_hash'])!=mesh_hash:
                    interpolation_s=perf_counter()-tick
                    costs.observe('interpolation',interpolation_s,len(field))
                reconstruct_s=recovery_s+interpolation_s
                reuse_costs=(reuse_costs+[online_s+reconstruct_s+decision_s])[-3:]
                online_estimate=float(np.median(reuse_costs))
                action='reuse'
            else:
                tick=perf_counter()
                field,em_report=base.solve_magnetic_state(setup,t,seed,linear_solver=em_linear)
                q,power,_=common.heat_output(base,setup,field)
                fom_s=perf_counter()-tick;fom_costs=(fom_costs+[fom_s])[-3:]
                action='fom_only'
                if args.mode in ('hybrid','cache'):
                    if not costs.samples['recovery']:
                        tick=perf_counter()
                        seed_recovery_costs(base,setup,field,costs,cache=is_cache)
                        if is_cache:
                            # Calibrate with the actual snapshot, including disk I/O.
                            # The probe is not an eligible anchor and is discarded.
                            probe=out/'cache_cost_probe.npz'
                            bt=perf_counter()
                            atomic_npz(probe,**cache_payload(setup,t,field,q,mesh_hash))
                            load_anchor(probe,p,setup.em.elemtype)
                            costs.observe('build',perf_counter()-bt,len(field))
                            probe.unlink()
                            for _ in range(3):
                                nt=perf_counter();qc=q.copy();float(2*volumes@qc)
                                costs.observe('network',perf_counter()-nt,1)
                        economic_probe_s=perf_counter()-tick
                    tick=perf_counter()
                    forecast_anchor=[coverage_policy.describe(t)]
                    def covered(proposed):
                        return coverage_policy.query(proposed,forecast_anchor)[0] is not None
                    future=forecast_reuses(t,history,np.diff(times[step:]),covered)
                    meshes=[r['mesh_hash'] for r in rows[-8:]]+[mesh_hash]
                    changes=[a!=b for a,b in zip(meshes,meshes[1:])]
                    cost_detail=costs.estimate(len(field),future,changes)
                    econ=ReuseEconomics(cost_detail['build_seconds'],cost_detail['online_seconds']).promote(
                        future,float(np.median(fom_costs)))
                    econ['cost_detail']=cost_detail
                    decision_s+=perf_counter()-tick
                    if econ['build'] and is_cache:
                        tick=perf_counter()
                        atomic_npz(out/f'cache_{step:04d}.npz',
                            **cache_payload(setup,t,field,q,mesh_hash))
                        anchors.append(t.copy());model_steps.append(step);action='fom_and_build'
                        coverage_policy.add(t)
                        model_at(step)
                        build_s=perf_counter()-tick;build_estimate=build_s
                        costs.observe('build',build_s,len(field))
                        anchor_error=dict(source=0.,power=0.)
                    elif econ['build']:
                        tick=perf_counter()
                        op=common.frozen_operator(setup,field)
                        model=common.build_shifted_cln(op,6,shift_hz=2000.,first_stages=2)
                        h=source_grams(base,setup,op,model.basis)
                        w=2*np.pi*p.frequency_hz
                        x=np.linalg.solve(model.K+1j*w*model.M,model.B*p.current_rms_a)
                        qr=w*w*np.einsum('i,eij,j->e',x.conj(),h,x,optimize=False).real
                        anchor_error=dict(source=float(np.sqrt(volumes@((qr-q)**2)/(volumes@(q*q)))),
                            power=abs(float(2*volumes@qr)/power-1))
                        if np.all(np.isfinite(qr)) and np.all(qr>=0):
                            atomic_npz(out/f'cln_{step:04d}.npz',K=model.K,M=model.M,b=model.B,H=h,
                                basis=model.basis,free_dofs=op.free_dofs,full_dofs=op.full_dof_count,
                                temperature=t,em_p=setup.em.skmesh.p,em_t=setup.em.skmesh.t,
                                em_cells=setup.em_cells,mesh_hash=mesh_hash)
                            anchors.append(t.copy());model_steps.append(step);action='fom_and_build'
                            coverage_policy.add(t)
                            # Charge the first disk load to offline construction;
                            # the candidate is cached for its next online use.
                            model_at(step)
                        else:action='fom_rejected_cln'
                        build_s=perf_counter()-tick;build_estimate=build_s
                        costs.observe('build',build_s,len(field))
            if not np.all(np.isfinite(q)) or np.min(q)<-1e-12*max(1.,np.max(q)):
                raise ArithmeticError('Nonfinite/negative physical Joule source')
            setup.source.values=q.copy()
            tick=perf_counter()
            monitor=base.mesh_assessment(setup,t,field)
            profile=base.radial_profile(setup,t,field)
            diagnostics_s=perf_counter()-tick
            row=dict(step=step,time_s=float(times[step]),action=action,anchor_step=selected,
                power_w=power,energy_j=energy,center_c=float(profile['temperature_c'][0]),
                surface_c=float(profile['temperature_c'][-1]),temperature_max_c=float(t.max()-273.15),
                temperature_min_c=float(t.min()-273.15),coverage=coverage,economics=econ,
                anchor_error=anchor_error,decision_s=decision_s,fom_s=fom_s,build_s=build_s,
                online_s=online_s,reconstruct_s=reconstruct_s,diagnostics_s=diagnostics_s,
                model_load_s=load_s,recovery_s=recovery_s,interpolation_s=interpolation_s,
                economic_probe_s=economic_probe_s,
                em_report=em_report,em_dofs=len(field),em_cells=setup.em.skmesh.nelements,
                radial_size_ratio=monitor['max_radial_size_ratio'],mesh_hash=mesh_hash,
                source_kind=('cached FEM source' if is_cache else 'CLN quadratic output')
                    if action=='reuse' else 'native FEM',**carried)
            row['compute_s']=perf_counter()-state_start+sum(carried[k] for k in ('heat_s','mesh_plan_s','remesh_s'))
            rows.append(row)
            if base._thermal_mesh_hash(setup)!=fixed_hash:raise RuntimeError('Thermal mesh changed')
            tick=perf_counter()
            base._save_state(out/f'state_{step:04d}.npz',setup,t,field,plan,step)
            atomic_npz(out/f'aux_{step:04d}.npz',q=q,
                history_dt=np.array([v[0] for v in history[-3:]]),
                history_dT=np.array([v[1] for v in history[-3:]]))
            row['state_output_s']=perf_counter()-tick
            restart=dict(rows=rows,events=events,model_steps=model_steps,energy_j=energy,
                elapsed_s=elapsed+perf_counter()-started,build_estimate_s=build_estimate,
                fom_costs=fom_costs,reuse_costs=reuse_costs,cost_samples=costs.samples)
            base._save_state(out/'checkpoint.npz',setup,t,field,plan,step,restart_data=restart)
            common.write_json(out/'ledger.json',restart)
            common.write_json(out/'progress.json',dict(step=step,time_s=float(times[step]),
                completed=step==len(times)-1,builds=len(model_steps),reuses=sum(r['action']=='reuse' for r in rows),
                fom_calls=sum(r['action']!='reuse' for r in rows),remeshes=len(events),
                elapsed_s=elapsed+perf_counter()-started,power_w=power,action=action))
            print('STATE',json.dumps({k:row[k] for k in ('step','time_s','action','compute_s','center_c','surface_c')}),flush=True)
        if step==len(times)-1 or (args.stop_after_time is not None and times[step]>=args.stop_after_time):break
        # Use the original lagged coupling and material-owned mesh planner.
        dt=float(times[step+1]-times[step]);tick=perf_counter()
        setup.source.values=q.copy()
        heat=base.Solver(setup.heat,times=times[step:step+2],initial_solution=t,
            max_iter=p.max_iter,relaxation=.7,adaptive_relaxation=True,
            linear_solver=heat_linear,nonlinear_method='newton')
        next_t=heat.solve_step(1,u_prev=t,transient=True)
        balance=base.thermal_balance(setup,t,next_t,dt)
        carried=dict(heat_s=perf_counter()-tick,balance_relative=balance['balance_relative'],
            heat_residual=heat.step_reports[-1]['residual'])
        tick=perf_counter();next_plan=base.local_plan(setup,t,previous=plan,field=field)
        carried['mesh_plan_s']=perf_counter()-tick;carried['remesh_s']=0.
        history=(history+[(dt,next_t-t)])[-3:];seed=field
        if next_plan.remesh_decision.remesh:
            tick=perf_counter()
            candidate,next_t,seed,transfer=base.remesh_state(setup,next_t,field,next_plan,
                output_directory=out/f'mesh_{step+1:04d}')
            setup=candidate;em_linear=base.RecycledLUSolver();mesh_hash=base._fingerprint(setup)
            carried['remesh_s']=perf_counter()-tick
            events.append(dict(step=step+1,time_s=float(times[step+1]),seconds=carried['remesh_s'],
                reason=next_plan.reason,trigger=next_plan.remesh_decision.reason,
                prediction_field=('cached FEM' if is_cache else 'CLN')
                    if rows[-1]['action']=='reuse' else 'FEM',transfer=transfer))
        t,plan=next_t,next_plan;energy+=rows[-1]['power_w']*dt
    summary=dict(completed=step==len(times)-1,end_time_s=float(times[step]),states=len(rows),
        builds=len(model_steps),reuses=sum(r['action']=='reuse' for r in rows),
        fom_calls=sum(r['action']!='reuse' for r in rows),remeshes=len(events),
        elapsed_s=elapsed+perf_counter()-started,compute_s=sum(r['compute_s'] for r in rows),
        source_hash_unchanged=common.sha(source)==config['native_sha256'],
        final_center_c=rows[-1]['center_c'],final_surface_c=rows[-1]['surface_c'],
        note='Actual adaptive coupled transient; source audits and reference comparison are separate.')
    common.write_json(out/'run_summary.json',summary)
    print('SUMMARY',json.dumps(summary),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=common.ROOT/'results/team36_hybrid')
    parser.add_argument('--end',type=float,default=250.)
    parser.add_argument('--mode',choices=['native','hybrid','cache'],default='hybrid')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--stop-after-time',type=float)
    parser.add_argument('--front-mean-mm',type=float,default=.25)
    parser.add_argument('--front-max-mm',type=float,default=.8)
    parser.add_argument('--temperature-radial-samples',type=int,default=16)
    parser.add_argument('--temperature-axial-samples',type=int,default=16)
    parser.add_argument('--fem-example',type=Path,required=True)
    parser.add_argument('--cost-calibration',type=Path,help='Timing JSON generated by team36_calibration.py; required in hybrid mode')
    args=parser.parse_args()
    common.configure(args.fem_example)
    common.output_directory(args.output)
    if not args.output.resolve().is_relative_to(common.ROOT):
        raise ValueError('All generated files must remain inside MOR')
    if (not all(np.isfinite(v) and v>=0 for v in (args.front_mean_mm,args.front_max_mm))
        or min(args.temperature_radial_samples,args.temperature_axial_samples)<2):
        raise ValueError('Nonnegative finite front limits and at least two samples per direction required')
    base,_=common.native()
    with base._output_lock(args.output.resolve()):run(args)


if __name__=='__main__':main()
