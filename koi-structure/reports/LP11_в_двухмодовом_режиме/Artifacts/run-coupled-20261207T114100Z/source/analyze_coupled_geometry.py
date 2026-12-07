#!/usr/bin/env python3
"""Factor experiment: fixed core-index radius times transition width."""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, platform, shutil, sys
from dataclasses import dataclass
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from fiber_modes import RadialProfile, FiberParameters, SolverOptions, analyze, measure_lp11, write_profile

RADII=(0.70,0.85,1.00,1.15)
WIDTHS=(0.10,0.20,0.30,0.40)
RC=4.1

@dataclass(frozen=True)
class Config:
    radius_um: float
    field_points: int
    samples_per_feature: int
    min_samples: int
    max_samples: int
    rip_nodes: int
    scan_points: int=240

def build(rs,w,nodes=4):
    core=RC*1e-6
    radius=np.concatenate(([0.0],np.linspace(rs*core,(rs+w)*core,nodes),[10e-6]))
    index=np.concatenate(([1.450],np.linspace(1.450,1.444,nodes),[1.444]))
    return RadialProfile(radius,index)

def options(cfg): return SolverOptions(samples_per_feature=cfg.samples_per_feature,min_samples=cfg.min_samples,max_samples=cfg.max_samples,scan_points=cfg.scan_points,field_points=cfg.field_points)

def run(rs,w,cfg,tag='base'):
    a=analyze(build(rs,w,cfg.rip_nodes),FiberParameters((1064e-9,),cfg.radius_um*1e-6),options=options(cfg))
    labels=sorted(m.label for m in a.modes)
    metric=None; error=''
    try: metric=measure_lp11(a,RC*1e-6)
    except Exception as e: error=str(e)
    return dict(tag=tag,r_start_over_Rc=rs,width_over_Rc=w,radius_um=cfg.radius_um,field_points=cfg.field_points,samples=cfg.samples_per_feature,min_samples=cfg.min_samples,max_samples=cfg.max_samples,rip_nodes=cfg.rip_nodes,field_grid_points=a.field_grid_points,integration_grid_points=a.integration_grid_points,mode_labels='|'.join(labels),search_complete=a.search_complete,warnings=' | '.join(a.warnings),rho=None if metric is None else metric.rho,rmax=None if metric is None else metric.rmax_over_rc,width595=None if metric is None else metric.width_5_95_over_rc,neff=None if metric is None else metric.effective_index,conf=None if metric is None else metric.confinement_fraction,error=error,analysis=a)

def write_csv(path,rows):
    keys=[]
    for row in rows:
        for k in row:
            if k!='analysis' and k not in keys: keys.append(k)
    with open(path,'w',encoding='utf-8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=keys); wr.writeheader(); wr.writerows([{k:v for k,v in r.items() if k!='analysis'} for r in rows])

def main():
    base=Config(300,64000,64,512,16384,4)
    records=[run(rs,w,base) for rs in RADII for w in WIDTHS]
    write_csv('metrics.csv',records)
    (Path('fields')).mkdir(exist_ok=True)
    (Path('profiles')).mkdir(exist_ok=True)
    for r in records:
        rs,w=r['r_start_over_Rc'],r['width_over_Rc']
        tag=f'r{rs:.2f}-w{w:.2f}'.replace('.','p')
        profile=build(rs,w,4)
        write_profile(Path('profiles')/f'profile_{tag}.csv',profile,radius_unit='um',metadata={'area_constant_Rc2':rs**2},overwrite=False)
        mode=next((m for m in r['analysis'].modes if m.label=='LP11'),None)
        if mode is not None:
            with open(Path('fields')/f'field_{tag}.csv','w',encoding='utf-8',newline='') as f:
                wr=csv.writer(f); wr.writerow(['radius_m','field']); wr.writerows(zip(mode.radial_radius,mode.radial_field))
    controls=[]
    for r in records:
        rs,w=r['r_start_over_Rc'],r['width_over_Rc']
        controls.append(run(rs,w,Config(300,32000,64,512,16384,4),'field'))
        controls.append(run(rs,w,Config(300,64000,128,512,32768,4),'integration'))
        controls.append(run(rs,w,Config(300,64000,64,512,16384,65),'rip'))
        controls.append(run(rs,w,Config(500,64000,64,512,16384,4),'radius'))
    write_csv('controls.csv',controls)
    fig,ax=plt.subplots(figsize=(8.3,5.5))
    colors={0.1:'#855fa4',0.2:'#2a7f9e',0.3:'#d1862d',0.4:'#468b4a'}
    marks={0.1:'o',0.2:'s',0.3:'^',0.4:'D'}
    for w in WIDTHS:
        group=[r for r in records if r['width_over_Rc']==w]
        valid=[r for r in group if r['rho']]
        invalid=[r for r in group if not r['rho']]
        ax.plot([r['r_start_over_Rc'] for r in valid],[r['rho'] for r in valid],marker=marks[w],color=colors[w],linewidth=1.8,markersize=6,label=f'ширина {w:.2f} Rc')
        for r in invalid: ax.scatter([r['r_start_over_Rc']],[0.915],marker='X',s=95,color=colors[w],edgecolor='white',linewidth=0.8,zorder=5)
    ax.axhline(1.0,color='#777',linewidth=1,linestyle='--')
    ax.text(0.67,1.006,'ρ = 1',color='#555',fontsize=9)
    ax.text(0.704,0.920,'LP11 отсутствует',ha='left',fontsize=9,color='#444')
    ax.text(1.136,0.923,'недопустимый набор мод',ha='right',fontsize=9,color='#444')
    ax.set_xlabel('Радиус начала перехода / радиус сердцевины')
    ax.set_ylabel('Нормированный радиус LP11, ρ')
    ax.set_xlim(0.65,1.19); ax.set_ylim(0.91,1.45); ax.grid(alpha=0.25)
    ax.legend(frameon=False,loc='upper right'); fig.tight_layout()
    fig.savefig('rho_by_transition_start.png',dpi=180); plt.close(fig)
    sources=[]
    for name in ('analyze_coupled_geometry.py','__init__.py','models.py','solver.py','analysis.py','io.py','plotting.py','profiles.py','test_fiber_modes.py'):
        p=Path(__file__).resolve().parent/name
        if p.is_file(): sources.append([f'source/{name}',hashlib.sha256(p.read_bytes()).hexdigest()])
    with open('sources.csv','w',encoding='utf-8',newline='') as f:
        wr=csv.writer(f); wr.writerow(['file','sha256']); wr.writerows(sources)
    print(json.dumps({'points':len(records),'admissible':sum(r['rho'] is not None for r in records),'controls':len(controls)},ensure_ascii=False))

if __name__=='__main__': main()
