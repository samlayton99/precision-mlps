"""Geometry-only refinement of the folded 4D product rule."""
import mpmath as mp
import numpy as np
from experiments.expJ05_sequential_qi_learning.common import legendre_rule_mp


def sphere_rule_4d(q):
    theta=[];weights=[]
    with mp.workdps(50):
        nodes,w=legendre_rule_mp(q)
        phi=[mp.pi*i/q for i in range(q)]
        base=[];base_w=[]
        for node,weight in zip(nodes,w):
            z=2*node-1;r=mp.sqrt(1-z*z)
            for angle in phi:
                base.append((r*mp.cos(angle),r*mp.sin(angle),z));base_w.append(weight/q)
        for j in range(q,0,-1):
            angle=mp.pi*j/(q+1);z=mp.cos(angle);r=mp.sin(angle)
            outer=2*r*r/(q+1)
            for point,weight in zip(base,base_w):
                theta.append([float(r*v) for v in point]+[float(z)])
                weights.append(float(outer*weight))
    return np.array(theta),np.array(weights)
