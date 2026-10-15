"""Ordinary physical gradients followed by fixed, per-neuron Adam rate vectors."""
import jax
import jax.numpy as jnp

from experiments.expH07_scale_acquisition.kernel import (
    EPSILON, GROUPS, TRACE as ORIGINAL_TRACE, evaluate, initial_state, loss, prediction, tangent)

TRACE = ORIGINAL_TRACE + ("lambda_step_rms", "center_step_over_h_rms", "readout_step_over_alpha_rms")


def make_step(x, y, learned_direction, h_ref, alpha):
    rms = lambda a: jnp.sqrt(jnp.mean(a*a))

    def step(state, rates):
        params, age = state["params"], state["step"]+1
        supplied = {k:jnp.where(rates[k] == 0,0.,state["gradient"][k]) for k in GROUPS}
        m = jax.tree.map(lambda a,b:.9*a+.1*b,state["m"],supplied)
        v = jax.tree.map(lambda a,b:.999*a+.001*b*b,state["v"],supplied)
        denominator = jax.tree.map(lambda a:jnp.sqrt(a/(1-.999**age)),v)
        direction = jax.tree.map(lambda a,b:(a/(1-.9**age))/(b+EPSILON),m,denominator)
        updated = {k:params[k]-rates[k]*direction[k] for k in GROUPS}
        if learned_direction:
            u = params["u"]-rates["u"]*tangent(params["u"],direction["u"])
            updated["u"] = u/jnp.linalg.norm(u,axis=1,keepdims=True)
        else:
            updated["u"] = params["u"]
        delta = jax.tree.map(lambda a,b:a-b,updated,params)
        angles = 2*jnp.arcsin(jnp.minimum(jnp.linalg.norm(delta["u"],axis=1)/2,1.))
        weight_delta = updated["gamma"][:,None]*updated["u"]-params["gamma"][:,None]*params["u"]
        mse,gradient = evaluate(updated,x,y,learned_direction)
        finite = jnp.array(True)
        for leaf in jax.tree.leaves((updated,m,v,gradient,mse)):
            finite &= jnp.all(jnp.isfinite(leaf))
        active = state["failed_at"] == 0
        valid = active & finite
        candidate = dict(params=updated,m=m,v=v,gradient=gradient,mse=mse)
        result = {k:jax.tree.map(lambda a,b:jnp.where(valid,a,b),value,state[k]) for k,value in candidate.items()}
        result.update(step=age,failed_at=jnp.where(active & ~finite,age,state["failed_at"]))
        trace = [mse,rms(delta["gamma"]),rms(delta["centers"]),rms(angles),rms(delta["c"]),
                 rms(weight_delta),rms(abs(updated["gamma"])-abs(params["gamma"]))]
        for group in GROUPS:
            trace.extend((rms(supplied[group]),rms(delta[group]),jnp.mean(denominator[group] <= EPSILON)))
        trace.extend((rms(h_ref*delta["gamma"]),rms(delta["centers"]/h_ref),rms(delta["c"]/alpha)))
        return result,jnp.where(valid,jnp.array(trace),jnp.nan)
    return step


def make_chunk(x,y,learned_direction,h_ref,alpha,length):
    step = jax.vmap(make_step(x,y,learned_direction,h_ref,alpha))

    @jax.jit
    def chunk(state,rates):
        return jax.lax.scan(lambda s,_:step(s,rates),state,None,length=length)
    return chunk
