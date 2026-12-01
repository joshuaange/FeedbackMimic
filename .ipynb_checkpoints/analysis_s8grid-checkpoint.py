import camb, os, numpy as np
h=0.68; ob=0.0226576; ns=0.965; As=2.1e-9
def s8(om):
    p=camb.CAMBparams(); p.set_cosmology(H0=100*h, ombh2=ob, omch2=om-ob, mnu=0.0, num_massive_neutrinos=0, nnu=3.046, tau=0.06)
    p.InitPower.set_params(As=As, ns=ns); p.set_matter_power(redshifts=[0.], kmax=10.0)
    r=camb.get_results(p); return r.get_sigma8_0()
print("fid", s8(0.143344))
g=np.linspace(0.10,0.20,41); v=np.array([s8(x) for x in g])
np.save(os.path.join(os.path.dirname(os.path.abspath(__file__)), "s8grid.npy"), np.vstack([g,v]))