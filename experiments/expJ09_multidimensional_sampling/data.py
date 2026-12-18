import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc


def uniform_ball(n,d,seed,sobol=True):
    if sobol:u=qmc.Sobol(d+1,scramble=True,seed=seed).random_base2(int(np.ceil(np.log2(max(n,2)))))[:n]
    else:u=np.random.default_rng(seed).random((n,d+1))
    normal=ndtri(np.clip(u[:,:d],1e-14,1-1e-14));normal/=np.linalg.norm(normal,axis=1)[:,None]
    return normal*u[:,d,None]**(1/d)


def sample(pattern,n,d,seed):
    if pattern in ['sobol','iid']:return uniform_ball(n,d,seed,pattern=='sobol')
    x=uniform_ball(n,d,seed);radius=np.linalg.norm(x,axis=1);direction=x/radius[:,None]
    rng=np.random.default_rng(seed+17)
    if pattern=='radial_shells':
        shells=max(3,int(round(n**(1/d))))
        r=((np.minimum((radius**d*shells).astype(int),shells-1)+.5)/shells)**(1/d)
        return direction*r[:,None]
    if pattern=='center_hole':return direction*(.45**d+(1-.45**d)*radius**d)[:,None]**(1/d)
    if pattern=='boundary_heavy':return direction*radius[:,None]**.25
    if pattern=='half_ball':x[:,0]=abs(x[:,0]);return x
    if pattern=='clustered':
        crng=np.random.default_rng(6031+d);centers=crng.normal(size=(3,d));centers*=.6/np.linalg.norm(centers,axis=1)[:,None]
        collected=[]
        while sum(len(v) for v in collected)<n:
            candidate=centers[rng.integers(0,3,n)]+rng.normal(scale=.11,size=(n,d))
            collected.append(candidate[np.linalg.norm(candidate,axis=1)<1])
        return np.vstack(collected)[:n]
    if pattern=='thin_slab':
        collected=[]
        while sum(len(v) for v in collected)<n:
            candidate=uniform_ball(max(2*n,128),d,int(rng.integers(1,2**30)),False)
            collected.append(candidate[abs(candidate[:,-1])<.12])
        return np.vstack(collected)[:n]
    raise ValueError(pattern)


def targets(x):
    d=x.shape[1];j=np.arange(d)
    v=np.cos(j+.4);v/=np.linalg.norm(v)
    u=np.sin(1.3*j+.7);u/=np.linalg.norm(u)
    center=.18*v
    rotation=np.linalg.qr(np.random.default_rng(1903+d).normal(size=(d,d)))[0]
    z=(x-center)@rotation
    gaussian=np.exp(-np.sum(z*z*np.linspace(3.,12.,d),axis=1))
    oscillatory=np.exp(-6*np.sum(x*x,axis=1))*(np.sin(6*(x@v))+.3*np.cos(9*(x@u)))
    shifted=x-.12*u
    rational=1/(1+np.sum(shifted**2*(1+.5*j),axis=1)+.3*(x@v)**2)
    phase=3*x[:,0]*x[:,1]
    for k in range(2,d):phase+=1.5*x[:,k-1]*x[:,k]
    interaction=np.exp(.3*(x@v))*np.cos(phase)
    ridge=np.tanh(3.5*(x@v)+.2)
    bump=np.maximum(0.,1-np.sum((x+.1*u)**2,axis=1)/.55**2)**3
    return np.column_stack((gaussian,oscillatory,rational,interaction,ridge,bump))
