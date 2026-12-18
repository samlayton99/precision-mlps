from pathlib import Path
import math
import mpmath as mp
import numpy as np
from scipy.special import roots_legendre
from scipy.stats import qmc
from experiments.expJ04_modal_qi_holdout.basis import construction,network,laguerre_rule
from experiments.expJ04_modal_qi_holdout.targets import evaluate
from experiments.expJ03_modal_qi_learning.run import polar_points

ROOT=Path(__file__).resolve().parents[2]


def legendre_rule_mp(n):
    starting,_=roots_legendre(n);nodes=[];weights=[]
    def pair(z):
        p0,p1=mp.mpf(1),z
        for k in range(1,n):p0,p1=p1,((2*k+1)*z*p1-k*p0)/(k+1)
        return p0,p1
    for value in starting:
        z=mp.mpf(float(value))
        for _ in range(3):
            p0,p1=pair(z);derivative=n*(z*p1-p0)/(z*z-1);z-=p1/derivative
        p0,p1=pair(z);derivative=n*(z*p1-p0)/(z*z-1)
        nodes.append((z+1)/2);weights.append(1/((1-z*z)*derivative*derivative))
    return nodes,weights


def chebyshev_u(z,degree):
    z=np.asarray(z);polynomials=[np.ones_like(z)]
    if degree:polynomials.append(2*z)
    for _ in range(1,degree):polynomials.append(2*z*polynomials[-1]-polynomials[-2])
    return np.stack(polynomials,axis=-1)


def accurate_bias(anchor,weights,gamma,centers):
    activation=np.tanh(-gamma*centers)
    return anchor-np.array([math.fsum((activation[:,None]*weights[:,:,j]).ravel())
                            for j in range(weights.shape[-1])])


def disk_sobol(power,seed,radius=1):
    u=qmc.Sobol(2,scramble=True,seed=seed).random_base2(power)
    angle=2*np.pi*u[:,1]
    return radius*np.sqrt(u[:,0,None])*np.column_stack((np.cos(angle),np.sin(angle)))


def relative(prediction,truth,q=None):
    if q is None:return np.linalg.norm(prediction-truth,axis=0)/np.linalg.norm(truth,axis=0)
    return np.sqrt(np.sum(q[:,None]*(prediction-truth)**2,axis=0)/np.sum(q[:,None]*truth**2,axis=0))
