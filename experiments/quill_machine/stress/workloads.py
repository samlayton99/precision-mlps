"""Programs plus independent references. The host only encodes inputs and checks results."""
from dataclasses import dataclass
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path

from .common import I
from src.quill_ops.dynamics import oracle


@dataclass
class Case:
    name: str
    family: str
    program: list
    data: dict
    # Output register -> dense values or (values, presence)
    answers: dict


def vector(x):
    return np.repeat(x[:,None],len(x),axis=1)


def cases(n,seed,symmetric=True):
    rng=np.random.default_rng(seed)
    eye=np.eye(n)
    graph=rng.random((n,n))<.4
    np.fill_diagonal(graph,False)
    edges=graph|graph.T
    directed=csr_matrix(graph)
    def add(name,pg,data,answers,family="graph"):
        yield Case(name,family,pg,data,answers)

    # Reachability in both directions is the SCC equivalence relation.
    reach=graph|eye.astype(bool)
    labels=connected_components(directed,directed=True,connection="strong")[1]
    scc=labels[:,None]==labels[None,:]
    via=I("via",0,0,0,"and",accum="or")
    yield from add("strong components",[via,I("zip",2,0,0,"and",tb=True)],
                   {0:(reach,reach)},{2:(scc,scc)})

    components=connected_components(csr_matrix(edges),directed=False)[1]
    labels=np.array([np.flatnonzero(components==i).min()+1 for i in components])
    yield from add("component labels",[I("mxv",1,0,1,"second","min",accum="min",repeat=0)],
                   {0:(edges,edges),1:vector(np.arange(n)+1)},{1:vector(labels)})

    # Lower-oriented triangles count once, independent triple enumeration.
    lower=np.tril(edges,-1)
    count=sum(int(edges[i,j] and edges[j,k] and edges[k,i])
              for i in range(n) for j in range(i) for k in range(j))
    yield from add("triangle count",[
        I("mxm",1,0,0,"one",mask=0,replace=True), I("rows",1,1,1), I("rows",2,1,1,ta=True)],
        {0:(lower,lower)},{2:(np.full((n,n),count),np.full((n,n),count>0))})

    # Neighbors with an edge between them must not appear in link predictions.
    walks=edges.astype(int)@edges.astype(int)
    forbid=edges|eye.astype(bool)
    predict=(walks>0)&~forbid
    yield from add("link prediction",[I("mxm",2,0,0,"one",mask=1,complement=True,replace=True)],
                   {0:(edges,edges),1:(forbid,forbid)},{2:(walks*predict,predict)})

    # No diagonal seed. The diagonal after closure gives shortest nonempty cycles.
    weight=rng.integers(1,10,(n,n))
    D=shortest_path(csr_matrix(weight*graph),directed=True)
    cycles=np.where(graph,weight+D.T,np.inf).min(1)
    finite=np.isfinite(cycles)
    yield from add("shortest cycles",[
        I("via",0,0,0,"add",accum="min"), I("zip",2,0,0,mask=1,replace=True),
        I("rows",2,2,2,reduce="min")],
        {0:(weight,graph),1:(eye,eye)},{2:(vector(np.where(finite,cycles,0)),vector(finite))})

    # Widest paths verified via reachability with decreasing thresholds.
    wide=eye*10
    for threshold in range(1,10):
        reachable=np.isfinite(shortest_path(csr_matrix(graph&(weight>=threshold)),
                                            directed=True,unweighted=True))
        wide=np.maximum(wide,threshold*reachable)
    yield from add("widest paths",[I("via",0,0,0,"min",accum="max")],
                   {0:(weight*graph+eye*10,reach)},{0:(wide,wide>0)})

    # Signed weights are cycle safe by construction on a DAG.
    dag=np.triu(graph,1)
    scores=rng.integers(-4,6,(n,n))*dag
    where=dag|eye.astype(bool)
    longest=-shortest_path(csr_matrix((-scores[dag],np.nonzero(dag)),shape=(n,n)),
                           method="BF",directed=True)
    finite=np.isfinite(longest)
    yield from add("DAG longest paths",[I("via",0,0,0,"add",accum="max")],
                   {0:(scores,where)},{0:(np.where(finite,longest,0),finite)})

    # Log-domain Dijkstra supplies a different reference for max-times.
    probabilities=rng.uniform(.5,.99,(n,n))*graph+eye
    distance=shortest_path(csr_matrix((-np.log(probabilities[graph]),np.nonzero(graph)),shape=(n,n)),
                           directed=True,method="D")
    yield from add("reliable paths",[I("via",0,0,0,"product",accum="max")],
                   {0:(probabilities,reach)},{0:(np.exp(-distance),np.isfinite(distance))},"quill graph")

    # Standard column-stochastic transition with uniform treatment of sinks.
    p=graph.astype(float)
    p[:,p.sum(0)==0]=1
    p=p/p.sum(0)
    start=rng.random(n)
    start/=start.sum()
    y=start
    for _ in range(6):
        y=.85*(p@y)+.15*start
    yield from add("personalized PageRank (6)",[
        I("mxv",3,0,1,"product"),I("zip",1,3,2,"add")]*6,
        {0:p*.85,1:vector(start),2:vector(start*.15)},{1:vector(y)},"quill graph")

    # Repeated score updates. Emission changes on each of four observations.
    emissions=rng.uniform(.2,.95,(4,n))
    pg=[]
    prob=start
    best=start
    for obs in emissions:
        prob=(p@prob)*obs
        best=np.max(p*best[None,:],axis=1)*obs
    args={0:p,1:vector(start),**{i+2:vector(v) for i,v in enumerate(emissions)}}
    for reducer,ans,name in [("add",prob,"HMM forward"),("max",best,"Viterbi scores")]:
        pg=[]
        for j in range(4):
            pg += [I("mxv",1,0,1,"product",reducer),I("zip",1,1,j+2,"product")]
        yield from add(name,pg,args,{1:vector(ans)},"quill graph")

    # Message dependence on both the edge parameter and the current source state.
    coeff=rng.uniform(-.45,.45,(n,n))
    state=rng.uniform(-.6,.6,n)
    z=state
    prog=[]
    for step in range(4):
        z=np.max(coeff*np.exp(-.4*coeff**2*(1+.4*z)+.2*z),axis=1)
        z=np.min(np.sin(1.5*coeff)*np.exp(-.25*(coeff-.6*z)**2),axis=1)
        prog += [I("mxv",1,0,1,"diffusion","max"),I("mxv",1,0,1,"phase","min")]
    yield from add("nonlinear network (8)",prog,{0:coeff,1:vector(state)},
                   {1:vector(z)},"quill graph")

    # Hybrid dynamical system. Local half-unit pendulum flows alternate
    # with an instantaneous stochastic mixing of angular velocities.
    extra=np.random.default_rng(seed+50000)
    q0,v0=extra.uniform(-.32,.32,(2,n))
    q,v=q0,v0
    pg=[]
    mix=p.T.copy()
    for j in range(4):
        src=2*(j%2)
        pg.extend([I("zip",2-src,src,1,"forward_q"), I("zip",3,src,1,"forward_v"),
                   I("mxv",1,4,3,"product")])
        q,v=oracle(np.column_stack((q,v))).T
        v=mix@v
    yield from add("coupled pendulums (4)",pg,{0:vector(q0),1:vector(v0),4:mix},
                   {0:vector(q),1:vector(v)},"hybrid")

    # Empirical two-sample kernel statistic. Output is n² times biased MMD².
    def gram(u,w):
        return np.exp(-.6*(u[:,None]**2+w[None,:]**2)+.32*np.outer(u,w))
    mmd=gram(q0,q0).sum()+gram(v0,v0).sum()-2*gram(q0,v0).sum()
    yield from add("two-sample kernel statistic",[
        I("zip",2,0,0,"heat",tb=True), I("zip",3,1,1,"heat",tb=True),
        I("zip",4,0,1,"heat",tb=True), I("zip",2,2,3,"add"),
        I("zip",2,2,4,"sub"), I("zip",2,2,4,"sub"),
        I("rows",2,2,2), I("rows",2,2,2,ta=True)],
        {0:vector(q0),1:vector(v0)},{2:np.full((n,n),mmd)},"hybrid")

    # Aggregate log survival over all exposures while the risk field diffuses.
    contact=extra.uniform(.1,.8,(n,n))*reach
    risk0=extra.uniform(.05,.6,n)
    risk=risk0
    survival=np.ones(n)
    for _ in range(6):
        survival*=np.prod(1-.2*contact*risk,axis=1)
        risk=mix@risk
    yield from add("diffusing exposure risk (6)",[
        I("mxv",3,0,1,"log_survival",accum="add"),I("mxv",1,2,1,"product")]*6,
        {0:(contact,reach),1:vector(risk0),2:mix},
        {1:vector(risk),3:vector(np.log(survival))},"hybrid")

    # Finite-horizon deterministic control. The network forms edge rewards
    # from two attributes, then finds optimal discounted values, no policy.
    reward=gram(q0,v0)/4
    val=np.zeros(n)
    for _ in range(5):
        val=np.array([max(reward[i,j]+.45*val[j] for j in np.flatnonzero(reach[i]))
                      for i in range(n)])
    policy=[I("zip",2,0,1,"heat"),I("zip",2,2,3,"product")]
    policy+=[I("zip",5,5,4,"product"),I("mxv",5,2,5,"add","max")]*5
    yield from add("discounted optimal values (5)",policy,
        {0:(vector(q0),reach),1:(vector(v0).T,reach),3:np.full((n,n),.25),
         4:np.full((n,n),.45),5:np.zeros((n,n))},{5:vector(val)},"hybrid")

    # The next group uses dense mathematical references, not the executor.
    a,b=rng.uniform(-.6,.6,(2,n,n))/np.sqrt(n)
    yield from add("commutator",[
        I("mxm",2,0,1,"product"),I("mxm",3,1,0,"product"),I("zip",2,2,3,"sub")],
        {0:a,1:b},{2:a@b-b@a},"matrix")

    yield from add("squared distances",[
        I("zip",2,0,0,"product"),I("rows",2,2,2),I("zip",3,1,1,"product"),I("rows",3,3,3),
        I("zip",4,2,3,"add",tb=True),I("mxm",5,0,1,"product",tb=True),
        I("zip",4,4,5,"sub"), I("zip",4,4,5,"sub")],
        {0:a,1:b},{4:np.sum((a[:,None,:]-b[None,:,:])**2,axis=2)},"matrix")

    yield from add("centered scatter",[
        I("mxm",2,1,0,"product"),I("zip",3,0,2,"sub"),I("mxm",4,3,3,"product",ta=True)],
        {0:a,1:np.full((n,n),1/n)},{4:(a-a.mean(0)).T@(a-a.mean(0))},"matrix")

    yield from add("derivative of matrix cube",[
        I("mxm",2,0,0,"product"),I("mxm",3,2,1,"product"),
        I("mxm",3,1,2,"product",accum="add"),I("mxm",4,0,1,"product"),
        I("mxm",3,4,0,"product",accum="add")],
        {0:a,1:b},{3:a@a@b+a@b@a+b@a@a},"matrix")

    # A and the iterate 0.5*inverse(A) are both in range.
    well=.8*eye+.01*a
    y=.6*eye
    for _ in range(3):
        y=2*y-2*y@well@y
    yield from add("Newton-Schulz inverse (3)",[
        I("mxm",2,0,1,"product"),I("zip",2,2,2,"add"),
        I("zip",2,3,2,"sub"),I("mxm",1,1,2,"product",accum="add")]*3,
        {0:well,1:.6*eye,3:eye},{1:y},"matrix")

    # Six affine fixed-point steps for (I-A)x=b. Supplies iteration matrix, RHS.
    a1=a/(2*max(1.,np.linalg.norm(a,ord=np.inf)))
    rhs=state*.25
    poly=sum(np.linalg.matrix_power(a1,j) for j in range(6))
    yield from add("fixed-point solve (6)",[
        I("mxv",2,0,1,"product"),I("zip",1,2,3,"add")]*6,
        {0:a1,1:np.zeros_like(a),3:vector(rhs)},{1:vector(poly@rhs)},"matrix")

    # Round trips exercise re-use of two registers for both live coordinates.
    initial=rng.uniform(-.45,.45,(n,n,2))
    data={0:initial[...,0],1:initial[...,1]}
    for sequence,name in [(["forward"]*6,"pendulum (6)"),
                          (["forward","damped","reverse"]*2,"switched pendulum"),
                          (["forward","reverse"]*3,"time reversal")]:
        prog=[]
        current=initial.reshape(-1,2)
        for j,mode in enumerate(sequence):
            src=2*(j%2)
            dst=2-src
            prog+=[I("zip",dst+k,src,src+1,mode+suffix)
                   for k,suffix in enumerate(("_q","_v"))]
            current=oracle(current,["forward","damped","reverse"].index(mode))
        ref=initial if name=="time reversal" else current.reshape(n,n,2)
        yield from add(name,prog,data,{0:ref[...,0],1:ref[...,1]},"flow")

    # Three-term recurrence for T_4(A), using bounded intermediate products.
    # Non-normal inputs can push T2 outside the bank input interval even
    # with ||x|| small. Test that case separately as a rejection control.
    x=(a1+a1.T)*.5 if symmetric else a1
    prog=[]
    for l,r,d in [(0,1,2),(2,0,3),(3,2,4)]:
        prog+=[I("mxm",d,0,l,"product"),I("zip",d,d,d,"add"),I("zip",d,d,r,"sub")]
    t4=8*np.linalg.matrix_power(x,4)-8*x@x+eye
    yield from add("Chebyshev T4",prog,{0:x,1:eye},{4:t4},"matrix")
