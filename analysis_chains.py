import numpy as np, glob, sys, os, pandas as pd
from scipy.stats import chi2, norm
R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "mcmc")
g,v=np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "s8grid.npy")); v*=0.82595/0.8255004085884208
h=0.68; OMF=0.143344/h**2; S8F=0.82595
def load(name, burn=0.3):
    fs=[f for f in sorted(glob.glob(f"{R}/{name}.*.txt")) if f.split('.')[-2].isdigit()]
    dfs=[]
    for f in fs:
        hdr=open(f).readline().lstrip('#').split()
        d=pd.read_csv(f,sep=r'\s+',comment='#',names=hdr); dfs.append(d.iloc[int(burn*len(d)):])
    d=pd.concat(dfs,ignore_index=True)
    d['Om']=d.omega_m/h**2; d['s8']=np.interp(d.omega_m,g,v)*np.sqrt(d.A_s/2.1e-9)
    return d
def ms(d,cols=('Om','s8'),w=None):
    w=d.weight.values if w is None else w
    X=d[list(cols)].values; m=np.average(X,0,w); C=np.cov(X.T,aweights=w); return m,C
def sig(Q,dof=2): return norm.isf(chi2.sf(Q,dof)/2)
names={'LCDM':['LCDM_DES_50_cobaya','LCDM_DES_60_cobaya','LCDM_DES_70_cobaya'],
 'prefFB':['LCDM_hat0p0_DES_mock_seed50'],'prefFDM':['FDM_preferred_DES_mock_seed50'],
 'extFB':[f'LCDM_hat0p0_axfraction05_DES_mock_seed{s}' for s in (50,60,70)],
 'extFDM':[f'FDM_axfraction05_DES_mock_seed{s}' for s in (50,60,70)],
 'extFDMcal':['FDM_axfraction05_DES_mock_seed50_calibrated']}
D={k:[load(n) for n in v_] for k,v_ in names.items()}
fid=np.array([OMF,S8F])
print(f"fiducial Om={OMF:.4f} s8={S8F}")
print("\n== posterior means, and bias vs FIDUCIAL (single covariance) vs bias vs LCDM seed50 catalogue (C1+C2) ==")
mL,CL=ms(D['LCDM'][0])
for k in D:
    for i,d in enumerate(D[k]):
        m,C=ms(d); dm=m-fid; Qf=dm@np.linalg.solve(C,dm)
        dl=m-mL; Ql=dl@np.linalg.solve(C+CL,dl)
        print(f"{k:9s} {names[k][i]:45s} Om={m[0]:.4f}±{np.sqrt(C[0,0]):.4f} s8={m[1]:.4f}±{np.sqrt(C[1,1]):.4f}  vsFid={sig(Qf):.1f}σ  vsLCDM50={sig(Ql):.1f}σ")
print("\n== extreme FDM vs extreme feedback, all 9 pairings ==")
qs=[];qs1=[]
for i,a in enumerate(D['extFDM']):
    for j,b in enumerate(D['extFB']):
        ma,Ca=ms(a); mb,Cb=ms(b); d=ma-mb
        Q=d@np.linalg.solve(Ca+Cb,d); Q1=d@np.linalg.solve(0.5*(Ca+Cb),d)
        qs.append(sig(Q)); qs1.append(sig(Q1))
print("C1+C2 :", np.round(sorted(qs),1), " mean %.1f"%np.mean(qs))
print("single-C (avg):", np.round(sorted(qs1),1), " mean %.1f"%np.mean(qs1))
# realisation-averaged expected separation
mA=np.mean([ms(a)[0] for a in D['extFDM']],0); mB=np.mean([ms(b)[0] for b in D['extFB']],0)
CA=np.mean([ms(a)[1] for a in D['extFDM']],0); CB=np.mean([ms(b)[1] for b in D['extFB']],0)
d=mA-mB; print("seed-averaged means: FDM",np.round(mA,4)," FB",np.round(mB,4))
print("expected sep (mean shift, C1+C2): %.1fσ ; (mean shift, single C): %.1fσ"%(sig(d@np.linalg.solve(CA+CB,d)),sig(d@np.linalg.solve(0.5*(CA+CB),d))))
for k in ('extFDM','extFB','LCDM'):
    mm=np.mean([ms(x)[0] for x in D[k]],0); CC=np.mean([ms(x)[1] for x in D[k]],0); dd=mm-fid
    sc=np.std([ms(x)[0] for x in D[k]],0,ddof=1)
    print(f"{k}: seed-mean bias vs fiducial {sig(dd@np.linalg.solve(CC,dd)):.1f}σ ; scatter of means Om {sc[0]:.4f} s8 {sc[1]:.4f}")
print("\n== importance reweight extreme-feedback seed50 to WL prior width 0.01 / 0.015 ==")
d=D['extFB'][0]
c0,cM,cz=-0.05217854442372193,0.9684987406289811,-0.018315771464976323
for s in (0.02,0.015,0.01):
    lw=sum(-0.5*((d[p]-c)**2)*(1/s**2-1/0.02**2) for p,c in (('b_WL_0',c0),('b_WL_M',cM),('b_WL_z',cz)))
    w=d.weight.values*np.exp(lw-lw.max()); ess=w.sum()**2/(w**2).sum()
    m,C=ms(d,w=w); dm=m-fid; dl=m-mL
    print(f"width {s}: Om={m[0]:.4f} s8={m[1]:.4f}  vsFid={sig(dm@np.linalg.solve(C,dm)):.1f}σ  vsLCDM50={sig(dl@np.linalg.solve(C+CL,dl)):.1f}σ  ESS={ess:.0f}")
print("\n== chain sizes / convergence proxy ==")
for k in D:
    for i,d in enumerate(D[k]): print(k,i,len(d),"ESS~%.0f"%(d.weight.sum()**2/(d.weight**2).sum()))
