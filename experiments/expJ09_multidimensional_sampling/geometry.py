"""Probability-normalized real hyperspherical harmonics and refined quadrature."""
import numpy as np
import mpmath as mp
from scipy.special import eval_gegenbauer,gammaln,roots_genlaguerre,roots_jacobi


def harmonics(x,degree):
    angle=np.arctan2(x[:,1],x[:,0]);Y=[np.ones((len(x),1))]
    Y.extend(np.sqrt(2)*np.column_stack((np.cos(l*angle),np.sin(l*angle))) for l in range(1,degree+1))
    for dim in range(3,x.shape[1]+1):
        radius=np.linalg.norm(x[:,:dim],axis=1)
        t=np.divide(x[:,dim-1],radius,out=np.zeros(len(x)),where=radius>0)
        transverse=np.sqrt(np.maximum(0.,1-t*t));next_Y=[]
        logc=gammaln(dim/2)-.5*np.log(np.pi)-gammaln((dim-1)/2)
        for ell in range(degree+1):
            pieces=[]
            for m in range(ell+1):
                lam=m+(dim-2)/2;n=ell-m
                logh=np.log(np.pi)+(1-2*lam)*np.log(2)+gammaln(n+2*lam)-gammaln(n+1)-np.log(n+lam)-2*gammaln(lam)
                value=np.exp(-.5*(logc+logh))*transverse**m*eval_gegenbauer(n,lam,t)
                pieces.append(value[:,None]*Y[m])
            next_Y.append(np.column_stack(pieces))
        Y=next_Y
    return Y


def laguerre_rule(n,alpha):
    initial,_=roots_genlaguerre(n,alpha);nodes=[];weights=[]
    with mp.workdps(60):
        a=mp.mpf(alpha)
        def pair(z):
            previous,current=mp.mpf(1),1+a-z
            for k in range(1,n):previous,current=current,((2*k+1+a-z)*current-(k+a)*previous)/(k+1)
            return previous,current
        for start in initial:
            z=mp.mpf(float(start))
            for _ in range(3):
                prev,cur=pair(z);derivative=(n*cur-(n+a)*prev)/z;z-=cur/derivative
            prev,cur=pair(z);derivative=(n*cur-(n+a)*prev)/z
            weight=mp.gamma(n+a+1)/(mp.gamma(n+1)*mp.gamma(a+1)*z*derivative**2)
            nodes.append(float(z));weights.append(float(weight))
    return np.array(nodes),np.array(weights)


def radial_rule(n,dimension):
    eta=dimension/2-1;initial,_=roots_jacobi(n,0,eta);nodes=[];weights=[]
    with mp.workdps(60):
        b=mp.mpf(eta)
        def pair(z):
            previous,current=mp.mpf(1),((b+2)*z-b)/2
            for k in range(1,n):
                A=2*(k+1)*(k+b+1)*(2*k+b)
                B=(2*k+b+1)*((2*k+b)*(2*k+b+2)*z-b*b)
                C=2*k*(k+b)*(2*k+b+2)
                previous,current=current,(B*current-C*previous)/A
            return previous,current
        for start in initial:
            z=mp.mpf(float(start))
            for _ in range(3):
                prev,cur=pair(z)
                derivative=(n*(-b-(2*n+b)*z)*cur+2*n*(n+b)*prev)/((2*n+b)*(1-z*z))
                z-=cur/derivative
            prev,cur=pair(z)
            derivative=(n*(-b-(2*n+b)*z)*cur+2*n*(n+b)*prev)/((2*n+b)*(1-z*z))
            nodes.append(float((1+z)/2));weights.append(1/((1-z*z)*derivative**2))
        total=sum(weights)
        weights=[float(w/total) for w in weights]
    return np.sqrt(np.array(nodes)),np.array(weights)
