"""Strong shared-embedding recurrent rival on exactly the same grammar, no latent labels at train time."""
import os,argparse,json
import numpy as np,pandas as pd,torch
from torch import nn
from torch.nn import functional as F
from experiment_context_bridge import generate_events,make_language,auc_unseen,ND,NN,NV

torch.set_num_threads(1)
V=ND+NN+NV+2
B,START=V-2,V-1

class RNNLM(nn.Module):
 def __init__(self,dim=40,tie=False):
  super().__init__();self.embed=nn.Embedding(V,dim);self.rnn=nn.GRU(dim,dim,batch_first=True)
  self.readout=nn.Linear(dim,V,bias=True);self.tie=tie
  if tie:self.readout.weight=self.embed.weight
 def forward(self,x):
  h,_=self.rnn(self.embed(x));return self.readout(h)

def run(seed,n,noise=0.35,epochs=20,tie=True):
 torch.manual_seed(seed+77)
 E,(zd,zn,zv,novel)=generate_events(seed,n,noise)
 stream=np.stack([np.full(n,START),np.where(E[:,0]<0,B,E[:,0]),ND+E[:,1],ND+NN+E[:,2]],axis=1).astype(np.int64)
 X=torch.from_numpy(stream[:,:-1]);Y=torch.from_numpy(stream[:,1:]);
 model=RNNLM(dim=40,tie=tie)
 optim=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.004)
 # Fixed deterministic uniform permutation per epoch; no class labels used in learning
 rng=np.random.default_rng(seed+4421)
 for ep in range(epochs):
  for idx in np.array_split(rng.permutation(n),max(1,int(np.ceil(n/128)))):
   pred=model(X[idx]); loss=F.cross_entropy(pred.reshape(-1,V),Y[idx].flatten())
   optim.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optim.step()
 with torch.no_grad():
  prefix=torch.tensor(np.stack([np.full(ND,START),np.arange(ND)],axis=1),dtype=torch.int64)
  logits=model(prefix)[:,-1,ND:ND+NN].cpu().numpy()
 return {'seed':seed,'n':n,'noise':noise,'tied':tie,'epochs':epochs,'auc':auc_unseen(logits,zd,zn,novel),'regular_auc':auc_unseen(logits,zd,zn,~novel),'train_loss':float(loss.detach().cpu())}

def main():
 a=argparse.ArgumentParser();a.add_argument('--seeds',type=int,default=8);a.add_argument('--epochs',type=int,default=20); a.add_argument('--n',type=int,default=4000);a.add_argument('--noise',type=float,default=.35);a.add_argument('--output',default=os.path.dirname(os.path.abspath(__file__)));opts=a.parse_args()
 res=[]
 for seed in range(opts.seeds):
  for tied in [False,True]:
   d=run(seed,opts.n,opts.noise,opts.epochs,tied)
   res.append(d);print('seed',seed,'tied',tied,'AUC',round(d['auc'],3),'loss',round(d['train_loss'],3),flush=True)
 pd.DataFrame(res).to_csv(os.path.join(opts.output,'synthetic_gru_rival_trials.csv'),index=False)
 print(pd.DataFrame(res).groupby('tied').auc.agg(['mean','std','min','max']).to_string())
if __name__=='__main__':main()
