"""Independent, local Point Set Diffusion implementation for STPP sets.

This is a clean-room implementation of the thinning/superposition construction
described by Lüdke et al. (ICLR 2025). It shares no source code with the
unlicensed reference repository. Coordinates are normalized to [-1, 1]^3.
"""
from __future__ import annotations
import math
from dataclasses import dataclass
import torch
from torch import nn
from torch.distributions import Categorical, Independent, MixtureSameFamily, Normal, Poisson
from .unified_model import LossResult


class PointSetDiffusion(nn.Module):
    is_set_model = True
    def __init__(self, *, hidden_dim=64, steps=32, components=16, layers=2, heads=4,
                 time_min=0., time_max=1., loc_min=(-1.,-1.), loc_max=(1.,1.),
                 mean_count=32., max_count=128):
        super().__init__(); self.steps=int(steps);self.components=int(components)
        self.mean_count=float(mean_count);self.n_max=int(max_count)
        lo=torch.tensor([time_min,*loc_min],dtype=torch.float32);hi=torch.tensor([time_max,*loc_max],dtype=torch.float32)
        self.register_buffer("raw_lo",lo);self.register_buffer("raw_span",(hi-lo).clamp_min(1e-6))
        self.point_in=nn.Linear(3,hidden_dim);self.step_emb=nn.Embedding(self.steps,hidden_dim)
        layer=nn.TransformerEncoderLayer(hidden_dim,heads,hidden_dim*4,batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,layers);self.classifier=nn.Linear(hidden_dim,1)
        self.mixture=nn.Sequential(nn.Linear(hidden_dim*2,hidden_dim*2),nn.GELU(),nn.Linear(hidden_dim*2,self.components*7))

    def project_parameters(self): pass
    def _norm(self,times,locations): return (torch.cat([times[...,None],locations],-1)-self.raw_lo)/self.raw_span*2-1
    def _pack(self,sets):
        b=len(sets);L=max(max(map(len,sets)),1);x=self.raw_lo.new_zeros((b,L,3));mask=torch.zeros((b,L),dtype=torch.bool,device=x.device)
        for i,s in enumerate(sets):
            if len(s): x[i,:len(s)]=s;mask[i,:len(s)]=True
        return x,mask
    def _encode(self,x,mask,n):
        h=self.point_in(x)+self.step_emb(n)[:,None,:]
        h=self.encoder(h,src_key_padding_mask=~mask)
        pooled=(h*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        return h,pooled
    def _params(self,pooled,n):
        z=self.mixture(torch.cat([pooled,self.step_emb(n)],-1)).view(len(n),self.components,7)
        return z[...,:3].tanh(),z[...,3:6].clamp(-5,2).exp(),torch.nn.functional.softplus(z[...,6]).add(1e-5)
    def _distribution(self,loc,scale,weight,L):
        mix=Categorical(probs=weight[:,None,:].expand(-1,L,-1))
        comp=Independent(Normal(loc[:,None,:,:].expand(-1,L,-1,-1),scale[:,None,:,:].expand(-1,L,-1,-1)),1)
        return MixtureSameFamily(mix,comp)
    def forward(self,times,locations,lengths,**_):
        points=self._norm(times,locations);sets=[];removed=[];labels=[]
        ns=torch.randint(0,self.steps,(len(lengths),),device=times.device)
        for i,L in enumerate(lengths.tolist()):
            alpha=math.cos((int(ns[i])+1)/self.steps*math.pi/2)**2
            keep=torch.rand(L,device=times.device)<alpha
            kept=points[i,:L][keep];removed.append(points[i,:L][~keep])
            noise_n=int(Poisson(torch.tensor((1-alpha)*self.mean_count,device=times.device)).sample().clamp(max=self.n_max))
            noise=torch.rand((noise_n,3),device=times.device)*2-1
            sets.append(torch.cat([kept,noise]));labels.append(torch.cat([torch.ones(len(kept),device=times.device),torch.zeros(noise_n,device=times.device)]))
        x,mask=self._pack(sets);y,_=self._pack([v[:,None].expand(-1,3) for v in labels]);h,pool=self._encode(x,mask,ns)
        logits=self.classifier(h).squeeze(-1);bce=torch.nn.functional.binary_cross_entropy_with_logits(logits[mask],y[...,0][mask],reduction="sum")/len(lengths)
        loc,scale,w=self._params(pool,ns);cum=w.sum(-1)*(mask.sum(-1)+1);ll=[]
        for i,r in enumerate(removed):
            if len(r): ll.append(self._distribution(loc[i:i+1],scale[i:i+1],w[i:i+1],len(r)).log_prob(r[None]).sum()-cum[i])
            else: ll.append(-cum[i])
        loss=(bce-torch.stack(ll).mean())/self.n_max
        return {"loss":loss,"nll":loss,"total_events":lengths.sum()}
    eval_forward=forward
    def compute_loss(self,out):
        return LossResult(out["loss"],out["nll"],out["total_events"],None,{})
    @torch.no_grad()
    def _denoise(self,sets,n):
        x,mask=self._pack(sets);ns=torch.full((len(sets),),n,device=x.device,dtype=torch.long);h,pool=self._encode(x,mask,ns)
        probs=self.classifier(h).squeeze(-1).sigmoid();loc,scale,w=self._params(pool,ns);out=[]
        for i,s in enumerate(sets):
            kept=s[torch.rand(len(s),device=x.device)<probs[i,:len(s)]]
            count=int(Poisson(w[i].sum()).sample().clamp(max=self.n_max-len(kept)))
            if count:
                d=self._distribution(loc[i:i+1],scale[i:i+1],w[i:i+1],count);added=d.sample()[0].clamp(-1,1)
                kept=torch.cat([kept,added])
            out.append(kept[:self.n_max])
        return out
    @torch.no_grad()
    def sample_conditional(self,history_times,history_locations,n_samples=1):
        hist=self._norm(history_times[None],history_locations[None])[0];cut=float(hist[-1,0]);answers=[]
        for _ in range(n_samples):
            count=int(Poisson(torch.tensor(self.mean_count,device=hist.device)).sample().clamp(min=1,max=self.n_max));sets=[torch.rand((count,3),device=hist.device)*2-1]
            for n in range(self.steps-1,-1,-1):
                sets=self._denoise(sets,n);future=sets[0][sets[0][:,0]>cut];sets=[torch.cat([hist,future])[:self.n_max]]
            future=sets[0][sets[0][:,0]>cut];answers.append((future+1)/2)
        return answers
