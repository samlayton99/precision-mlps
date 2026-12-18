"""Target-independent Hermite spaces and their canonical QI--Radon readouts."""
from pathlib import Path
import hashlib
import importlib.util
import json
import mpmath as mp
import numpy as np
from scipy.linalg import qr, solve_triangular, svdvals
from scipy.special import roots_laguerre
from experiments.expJ03_modal_qi_learning.run import polar_points

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'formalization/QIRadon/empirical/construction.py'
spec=importlib.util.spec_from_file_location('construction',SOURCE)
construction=importlib.util.module_from_spec(spec);spec.loader.exec_module(construction)
BANK_KEYS=['gaussian_envelope_precision','total_degree_levels','directions','scalar_intervals',
           'lambda','frequency_quadrature_order','frequency_quadrature_precision_digits',
           'basis_quadrature_radial','basis_quadrature_angular']


def indices(degree):
    return np.array([(i,n-i) for n in range(degree+1) for i in range(n+1)],dtype=int)


def hermite(z,degree,gaussian=True):
    h0=np.pi**(-.25)*(np.exp(-z*z/2) if gaussian else np.ones_like(z))
    out=[h0]
    if degree:out.append(np.sqrt(2)*z*h0)
    for n in range(1,degree):
        out.append(np.sqrt(2/(n+1))*z*out[-1]-np.sqrt(n/(n+1))*out[-2])
    return np.stack(out,axis=-1)


def values(x,pairs,precision=25.):
    scale=np.sqrt(2*precision)
    H=hermite(scale*x,int(pairs.max()))
    return scale*H[:,0,pairs[:,0]]*H[:,1,pairs[:,1]]


def laguerre_rule(order,digits=65):
    """Refine classical quadrature nodes and weights, not target parameters."""
    starting,_=roots_laguerre(order);nodes=[];weights=[]
    with mp.workdps(digits):
        def pair(z):
            previous,current=mp.mpf(1),1-z
            for n in range(1,order):
                previous,current=current,((2*n+1-z)*current-n*previous)/(n+1)
            return previous,current
        for start in starting:
            z=mp.mpf(float(start))
            for _ in range(3):
                previous,current=pair(z)
                z-=current/(order*(current-previous)/z)
            previous,current=pair(z)
            following=((2*order+1-z)*current-order*previous)/(order+1)
            nodes.append(float(z));weights.append(float(z/((order+1)**2*following**2)))
    return np.array(nodes),np.array(weights)


def scalar_frequency_readouts(config,order=None):
    order=order or config['frequency_quadrature_order']
    nodes,weights=laguerre_rule(order,config['frequency_quadrature_precision_digits'])
    frequencies=np.sqrt(4*config['gaussian_envelope_precision']*nodes)
    def profile(z):
        phase=np.asarray(z)[...,None]*frequencies
        return np.concatenate((np.cos(phase),np.sin(phase)),axis=-1)
    W,_=construction.encode(profile,config['scalar_intervals'],lam=config['lambda'])
    return nodes,weights,W


def encoder_columns(config,pairs,order=None):
    """Canonical profiles by Fourier slice + ramp filter + scalar QI.

    With beta=sqrt(2a), the positive-frequency variable is omega=beta sqrt(2u).
    The profile integral is beta int exp(-u) p_i(theta_x sqrt(2u))
    p_j(theta_y sqrt(2u)) times signed cosine (even degree) or sine (odd).
    Applying the linear scalar encoder to those frequency components first
    gives the same quadrature, without repeated large complex evaluations.
    """
    theta,alpha=construction.sphere_rule(2,config['directions'])
    geo=construction.geometry(config['scalar_intervals'],lam=config['lambda'])
    beta=np.sqrt(2*config['gaussian_envelope_precision'])
    nodes,weights,W=scalar_frequency_readouts(config,order)
    count=len(nodes);J=len(geo['centers']);M=len(theta)
    H=hermite(np.sqrt(2*nodes)[:,None,None]*theta[None],int(pairs.max()),gaussian=False)
    C=np.empty((1+J*M,len(pairs)))
    at0=np.tanh(-geo['gamma']*geo['centers'])
    for start in range(0,len(pairs),32):
        block=pairs[start:start+32]
        columns=np.empty((J,M,len(block)))
        for parity in (0,1):
            which=np.flatnonzero(block.sum(axis=1)%2==parity)
            if not len(which):continue
            ij=block[which]
            spectral=(beta*weights[:,None,None]*((-1.)**(ij.sum(axis=1)//2))[None,None,:]
                      *H[:,:,0,ij[:,0]]*H[:,:,1,ij[:,1]])
            coefficient=(W[:,parity*count:(parity+1)*count]@spectral.reshape(count,-1)).reshape(J,M,len(which))
            columns[:,:,which]=coefficient*alpha[None,:,None]
        C[1:,start:start+len(block)]=columns.transpose(1,0,2).reshape(J*M,len(block))
        anchor=np.zeros(len(block));comp=np.zeros_like(anchor)
        for m in range(M):
            term=at0@columns[:,m]-comp;updated=anchor+term;comp=(updated-anchor)-term;anchor=updated
        C[0,start:start+len(block)]=values(np.zeros((1,2)),block,config['gaussian_envelope_precision'])[0]-anchor
    return C,theta,geo


def build(config,out):
    assert set(config)==set(BANK_KEYS), 'The bank may receive only target-independent settings'
    out.mkdir(parents=True,exist_ok=True)
    config_file=out/'bank_config.json'
    if config_file.exists():assert json.loads(config_file.read_text())==config
    else:config_file.write_text(json.dumps(config,indent=2)+'\n')
    if (out/'bank.npz').exists():return load(out)
    pairs=indices(max(config['total_degree_levels']))
    print('Encoding independent Hermite basis:',len(pairs),'functions',flush=True)
    C,theta,geo=encoder_columns(config,pairs)
    np.save(out/'encoder_columns.npy',C)
    x,q=polar_points(config['basis_quadrature_radial'],config['basis_quadrature_angular'],True)
    F=np.sqrt(q[:,None])*values(x,pairs,config['gaussian_envelope_precision'])
    print('Orthonormalizing input basis:',F.shape,flush=True)
    triangular=qr(F,mode='r',overwrite_a=True,check_finite=False)[0][:len(pairs)].copy()
    del F
    spectra={}
    for degree in config['total_degree_levels']:
        dimension=(degree+1)*(degree+2)//2
        B=solve_triangular(triangular[:dimension,:dimension].T,C[:,:dimension].T,lower=True,check_finite=False).T
        print('Encoder SVD degree',degree,'matrix',B.shape,flush=True)
        if dimension==len(pairs):
            U,s,Vh=np.linalg.svd(B,full_matrices=False)
            modes=solve_triangular(triangular,Vh.T,check_finite=False)
            readouts=U*s
            probe=np.arange(0,len(B),max(1,len(B)//512))
            residual=np.linalg.norm(B[probe]-readouts[probe]@Vh)/np.linalg.norm(B[probe])
            assert residual<1e-12
            np.save(out/'readout_modes.npy',readouts)
            del U,readouts
        else:s=svdvals(B,overwrite_a=True,check_finite=False)
        spectra[str(degree)]=s.tolist()
        print('Spectrum endpoints',s[0],s[-1],flush=True)
        del B
    np.savez_compressed(out/'bank.npz',pairs=pairs,theta=theta,neuron_centers=geo['centers'],
                        gamma=geo['gamma'],triangular=triangular,input_mode_coefficients=modes,
                        singular_values=s,Vh=Vh,svd_probe_relative_residual=residual)
    (out/'spectra.json').write_text(json.dumps(spectra,indent=2)+'\n')
    metadata={'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
              'targets_used':False,'input_space':'Gaussian-windowed total-degree polynomials',
              'input_norm':'mean L2 on unit disk','output_norm':'Euclidean coefficients including bias',
              'scope':'Finite restrictions; full-space spectral convergence is not assumed.'}
    (out/'bank_metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return load(out)


def load(out):
    bank=dict(np.load(out/'bank.npz'))
    bank['readout_modes']=np.load(out/'readout_modes.npy',mmap_mode='r')
    bank['coefficient_columns']=np.load(out/'encoder_columns.npy',mmap_mode='r')
    return bank


def modes(x,bank,precision=25.):
    return values(x,bank['pairs'],precision)@bank['input_mode_coefficients']


def network(x,readouts,bank,progress=False):
    result=np.empty((len(x),readouts.shape[1]));J=len(bank['neuron_centers'])
    for start in range(0,len(x),128):
        block=x[start:start+128];total=np.zeros((len(block),readouts.shape[1]));comp=np.zeros_like(total)
        for lo in range(0,len(bank['theta']),8):
            theta=bank['theta'][lo:lo+8]
            z=bank['gamma']*((block@theta.T)[:,:,None]-bank['neuron_centers'])
            term=np.tanh(z).reshape(len(block),-1)@readouts[1+lo*J:1+(lo+len(theta))*J]
            adjusted=term-comp;updated=total+adjusted;comp=(updated-total)-adjusted;total=updated
        result[start:start+len(block)]=total+readouts[0]
        if progress and start%2048==0:print('Actual network validation',start,'/',len(x),flush=True)
    return result
