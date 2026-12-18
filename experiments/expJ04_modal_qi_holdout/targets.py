"""Held-out functions: this module is never imported by bank construction."""
import numpy as np


def evaluate(x,definitions):
    g,osc,rational=definitions
    angle=g['angle'];rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    z=(x-np.array(g['center']))@rotation
    first=np.exp(-np.sum(z*z*np.array(g['principal_precisions']),axis=1))
    second=(np.exp(-osc['precision']*np.sum(x*x,axis=1))*np.sin(x@np.array(osc['sin_frequency']))
            *np.cos(x@np.array(osc['cos_frequency'])))
    d=x-np.array(rational['center'])
    third=1/(1+np.sum(d*d*np.array(rational['precisions']),axis=1))
    return np.column_stack((first,second,third))
