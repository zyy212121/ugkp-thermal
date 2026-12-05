"""Compare computed contact area with each case’s experimental spreading data."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import sys

import numpy as np

def checkpoints(case, reader, kind):
    def restored(path):
        if kind != 'high':
            _, data=next(reader(path))
            value=lambda key:float(data[key][0])
            return (int(value('pStuck')),value('pTheta'),value('pDepositionArea'),
                    value('pColdFrozenArea'),value('puz'))
        states=reader(path)
        if len(states)!=1:
            raise ValueError(f'Expected one droplet in {path}')
        parcel=states[0]
        return (parcel.wall_state, parcel.contact_age_s, parcel.damage_or_deposition_area_m2,
                parcel.cold_frozen_area_m2, math.nan)
    values=[]
    for folder in case.iterdir():
        try:
            t=float(folder.name)
        except ValueError:
            continue
        if t==0:
            continue
        values.append((t,*restored(folder/'gpuResidentStrictParticles.dat')))
    values.sort()
    return np.array(values)

def collect(case, law, reader, run_root):
    trace=(run_root/f'{case}-{law}.log').read_text()
    if 'COLDWALL_INPUT_MISMATCH' in trace:
        raise ValueError('Impact inputs did not match')
    records=[]
    for line in trace.splitlines():
        if 'COLDWALL_STEP ' in line:
            fields=line.split('COLDWALL_STEP ',1)[1].split()
            if len(fields)!=9:
                raise ValueError(f'Incomplete record: {line}')
            records.append([float(x) for x in fields])
    step=np.array(records)
    if not len(step) or np.min(np.diff(step[:,0]))<=0:
        raise ValueError('Missing or unordered parcel samples')
    if not np.isfinite(step).all() or np.min(step[:,6]) < -1.e-15:
        raise ValueError('Invalid recorded contact area')
    snap=checkpoints(run_root/f'{case}-{law}',reader,case)
    active=snap[np.isin(snap[:,1],[2,3])]
    impact_time=np.median(active[:,0]-active[:,2])
    if np.max(abs(active[:,0]-active[:,2]-impact_time))>1.1e-6:
        raise ValueError('Inconsistent restart contact clock')
    diameter=dict(case1=.00122,low=.00061,high=.005)[case]
    beta=lambda areas:np.sqrt(4*np.maximum(0,areas)/np.pi)/diameter
    t=np.r_[0.,step[:,0]]*1000
    area=np.r_[0.,step[:,6]]
    if case!='high':
        if 'THERMAL_RUN_COMPLETE' not in trace:
            raise ValueError('Incomplete CHT run')
        detached=step[step[:,7]==1]
        if len(detached)>1 or (len(detached) and (snap[-1,1]!=0 or snap[-1,5]<=0)):
            raise ValueError('Detachment is inconsistent with the final checkpoint')
    elif snap[-1,0]<.01005-1e-10:
        raise ValueError('High-We run incomplete')
    frozen=max(step[:,4])
    for stamp,state,_,contact,_,_ in snap:
        stamp=(stamp-impact_time)*1000
        if stamp>t[-1]+1e-7 and state==1:
            t=np.r_[t,stamp]
            area=np.r_[area,contact]
    if case=='high' and t[-1]<9.998:
        raise ValueError('High-We wet footprint unavailable at end')
    peak_step=int(np.argmax(step[:,3]))
    spreading=np.diff(step[:peak_step+1,3])
    recoil=np.diff(step[peak_step:,3])
    wet=np.diff(area[np.argmax(area):])
    increases=int(np.count_nonzero(recoil>0))
    wet_increases=int(np.count_nonzero(wet>0))
    if increases or wet_increases or np.any(spreading<0):
        raise ValueError(f'{case}/{law}: nonmonotonic computed area ({increases}, {wet_increases})')
    plateau=beta(area[-1])
    stats={'impact_simulation_ms':float(1000*impact_time),
           'spreading_decreases':int(np.count_nonzero(spreading<0)),
           'liquid_recoil_increases':increases,'effective_recoil_increases':wet_increases,
           'recoil_steps_checked':int(recoil.size),
           'peak_age_ms':float(t[np.argmax(area)]),
           'peak_beta':float(beta(area).max()),'max_frozen_area_m2':float(frozen),
           'final_wall_state':int(snap[-1,1]),'restart_final_time_s':float(snap[-1,0])}
    if case!='high':
        stats['detach_age_ms']=float(detached[0,0]*1000) if len(detached) else None
        stats['final_outgoing_speed_m_s']=float(snap[-1,5])
    else:
        plateaub=beta(area[(t>=5)&(t<=10.001)])
        stats.update(last_written_contact_age_ms=float(t[-1]),plateau_mean=float(plateaub.mean()),plateau_min=float(plateaub.min()),
                    plateau_max=float(plateaub.max()),peak_area_m2=float(step[:,2].max()),
                    frozen_fraction_of_max=float(frozen/step[:,2].max()),
                    slope_2_3_per_ms=float(np.diff(np.interp([2.,3.],t,beta(area)))[0]))
        off=np.flatnonzero((t>stats['peak_age_ms']) & (np.abs(beta(area)-plateau)>1e-4))
        if len(off) and off[-1]+1<len(t):
            stats['plateau_onset_ms_1e_4_beta']=float(t[off[-1]+1])
    return t,beta(area),stats

def read_points(path):
    with path.open() as stream:
        data=list(csv.DictReader(stream))
    return [(float(r['time_ms']),float(r['beta']),r.get('kind','value')) for r in data]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('results',type=Path)
    ap.add_argument('archive',nargs='?',type=Path)
    ap.add_argument('--case', choices=('case1','low','high','all'))
    ap.add_argument('--baseline', choices=('before','axial'), default='before')
    args=ap.parse_args()
    root=args.results.resolve()
    if args.archive is None:
        args.archive=root/'fsh/reference'
    assets=Path(__file__).resolve().parent
    os.environ.setdefault('MPLCONFIGDIR',str(root/'mpl-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_path=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font_path)).get_name()
    sys.path.insert(0,str(assets.parents[2]/'tool/restart'))
    from thermal_particle_restart_current import iter_chunks
    cases = (
        ['case1', 'low', 'high'] if args.case == 'all'
        else [args.case] if args.case else ['low', 'high']
    )
    readers=dict.fromkeys(cases,iter_chunks)
    if 'high' in cases:
        sys.path.insert(0,str(args.archive/'examples/thermal/results'))
        from single_alumina_drop_validation import parse_particle_restart
        readers['high']=parse_particle_restart
    fig,axes=plt.subplots(1,len(cases),figsize=(7.4 if len(cases)==1 else 5.5*len(cases),4.8),
                         squeeze=False,layout='constrained')
    colors={'before':'#a54b28','axial':'#a54b28','after':'#00756f','experiment':'#193c91'}
    summary={}
    samples=[]
    histories=[]
    for ax,case in zip(axes[0],cases):
        points=read_points(assets/case/'assets'/'spreading-experiment.csv')
        vals=[v for v in points if v[2]=='value']
        tx,ex=np.array([v[:2] for v in vals]).T
        summary[case]={}
        ax.plot(tx,ex,'o-',lw=1.0,color=colors['experiment'],markersize=5.4,zorder=5,
                label='照片近壁接触宽度' if case!='high' else '实验铺展因子')
        baseline_label = '轴向时间下限' if args.baseline == 'axial' else '原回缩模型'
        for law,label,style in [(args.baseline, baseline_label,'--'),('after','热黏回缩修正','-')]:
            t,b,m=collect(case,law,readers[case],root/'tests')
            ax.plot(t,b,color=colors[law],lw=2.2,ls=style,label=label,
                    zorder=3 if law==args.baseline else 2)
            for tt,bb in zip(t,b):
                histories.append([case,law,tt,bb])
            if m.get('detach_age_ms') is not None:
                ax.plot(m['detach_age_ms'],0,'v',color=colors[law],zorder=5)
            at=np.interp(tx,t,b)
            samples.extend([[case,law,float(u),float(v),float(z)] for u,v,z in zip(tx,ex,at)])
            m['at_experimental_times']=dict(zip(map(str,tx),map(float,at)))
            m['photo_rmse_beta'] = float(np.sqrt(np.mean((at-ex)**2)))
            m['photo_max_abs_error_beta'] = float(np.max(abs(at-ex)))
            m['experimental_peak_beta'] = float(np.max(ex))
            m['experimental_photo_peak_ms'] = float(tx[np.argmax(ex)])
            if case != 'high':
                first_detached = next(time for time,_,kind in points if kind=='first_detached')
                m['experimental_detachment_interval_ms'] = [float(tx[-1]), first_detached]
            if case!='high':
                late=tx>tx[np.argmax(ex)]
                m['recoil_photo_max_absolute_difference']=float(np.max(abs(at[late]-ex[late])))
                m['recoil_photo_rms_difference']=float(np.sqrt(np.mean((at[late]-ex[late])**2)))
            if case=='high':
                m['rmse_seven_points']=float(np.sqrt(np.mean((at-ex)**2)))
            summary[case][law]=m
        ax.grid(color='#d9e0e5',lw=.7,alpha=.9)
        ax.spines[['top','right']].set_visible(False)
        ax.set_xlabel('撞击后的时间  (ms)')
        ax.set_ylabel('归一化直径  β')
        if case!='high':
            title='Case 1   ·   We = 5.63' if case=='case1' else 'Case 2   ·   We = 5.89'
            ax.set_title(title,loc='left',fontsize=13,fontweight='bold')
            first_detached=next(time for time,_,kind in points if kind=='first_detached')
            upper=max(first_detached, *(m['detach_age_ms'] or 0 for m in summary[case].values()))
            ax.set(xlim=(-.02,upper+.08*upper),ylim=(-.04,1.49))
            ax.axvspan(tx[-1],first_detached,color='#d8e2f5',alpha=.48,zorder=-1)
            ax.scatter([first_detached],[0],marker='o',s=44,facecolor='white',
                       edgecolor=colors['experiment'],linewidth=1.6,clip_on=False,zorder=8,
                       label='照片首次确认离壁')
            tick=.3 if case=='case1' else .15
            ax.set_xticks(np.arange(0,upper+.05,tick))
        else:
            ax.set_title('We ≈ 2300   ·   定温钢壁',loc='left',fontsize=13,fontweight='bold')
            ax.set(xlim=(-.1,10.16),ylim=(-.08,5.04))
            ax.set_xticks([0,1,2,3,4,5,6,8,10])
        ax.legend(frameon=False,loc='lower right' if case=='high' else 'lower left',fontsize=9,
                  bbox_to_anchor=(1.0,.06) if case=='high' else (0,.035))
    if 'high' in summary and args.baseline == 'before':
        ref=args.archive/'examples/thermal/results/single_drop_spreading_comparison.csv'
        with ref.open() as stream:
            original=[r for r in csv.DictReader(stream) if r['record_type']=='coldWall']
        rt,rb=np.array([[float(r['time_ms']),float(r['cold_beta'])] for r in original]).T
        old=summary['high']['before']
        old['archive_slope_2_3_per_ms']=float(np.diff(np.interp([2.,3.],rt,rb))[0])
        old['archive_beta_10_ms']=float(np.interp(10.,rt,rb))
        old['archive_beta_2_ms']=float(np.interp(2.,rt,rb))
    for fn,cols,rows in [('comparison-at-measurements.csv',['case','law','time_ms','experiment_beta','computed_footprint_beta'],samples),
                         ('solver-curves.csv',['case','law','time_ms','computed_footprint_beta'],histories)]:
        with (root/fn).open('w',newline='') as dest:
            writer=csv.writer(dest)
            writer.writerow(cols)
            writer.writerows(rows)
    (root/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
    fig.savefig(root/'coldwall-recoil-comparison.png',dpi=190)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':
    main()
