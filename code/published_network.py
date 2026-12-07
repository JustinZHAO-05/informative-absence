"""Softmax/BFGS implementation of Ambridge et al.'s original architecture.

60 lexical inputs, one causative input, four semantic inputs, three mutually
exclusive outputs, no hidden units, bias weights, range=.5, decay=.5.
The source is BinaryModeling.R in OSF 7f2dg, version-2 article section Model.
Use 48 sampled corpora (10,000 tokens), 50 BFGS iterations, with all lexical
input visible; child judgments never enter this corpus learner.
"""
import numpy as np
from scipy.special import logsumexp,softmax
from scipy.optimize import minimize,check_grad

def objective(w,X,Y,counts):
    W=w.reshape(X.shape[1],3);z=X@W;lp=z-logsumexp(z,axis=1,keepdims=True)
    loss=-np.sum(counts[:,None]*Y*lp)+.5*np.sum(W*W)
    grad=X.T@(counts[:,None]*(np.exp(lp)-Y))+W
    return float(loss),grad.ravel()

def fit_predictions(lex,seed=20261114):
    verbs=sorted(lex.verb.unique());v={s:i for i,s in enumerate(verbs)}
    onehot=np.eye(len(verbs))[[v[s] for s in lex.verb]]
    sem=lex[['EventMerge','Autonomy','Directive','Requires']].to_numpy(float)
    Y=lex[['LESS_TRANSPARENT','MORE_TRANSPARENT','OTHER']].to_numpy(float)
    X=np.column_stack([np.ones(len(lex)),onehot,Y[:,:2].sum(1),sem])
    wt=lex.Case_Weight.to_numpy(float);wt=wt/wt.sum()
    test=lex.drop_duplicates('verb').set_index('verb').loc[verbs]
    XT=np.column_stack([np.ones(len(verbs)),np.eye(len(verbs)),np.ones(len(verbs)),test[['EventMerge','Autonomy','Directive','Requires']].to_numpy(float)])
    rng=np.random.default_rng(seed);pred=[];info=[]
    # Central directional derivative check independent of the analytic gradient.
    w=rng.uniform(-.5,.5,X.shape[1]*3);direction=rng.normal(size=len(w));direction/=np.linalg.norm(direction);n=10000*wt;h=1e-5
    numerical=(objective(w+h*direction,X,Y,n)[0]-objective(w-h*direction,X,Y,n)[0])/(2*h)
    analytic=objective(w,X,Y,n)[1]@direction
    assert abs(numerical-analytic)<1e-5
    for i in range(48):
        counts=rng.multinomial(10000,wt);init=rng.uniform(-.5,.5,X.shape[1]*3)
        res=minimize(objective,init,args=(X,Y,counts),jac=True,method='BFGS',options={'maxiter':50,'gtol':1e-5})
        pred.append(softmax(XT@res.x.reshape(X.shape[1],3),axis=1))
        info.append(dict(run=i,iterations=int(res.nit),objective=float(res.fun),gradient_max=float(abs(res.jac).max()),stop=str(res.message)))
    return verbs,np.mean(pred,axis=0),info,abs(numerical-analytic)
