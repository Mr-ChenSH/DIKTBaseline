"""Local interpretation of Gao's DSN-KT equations 2-13. No external training scores."""
import torch
from torch import nn
import torch.nn.functional as F
from networks import ffn


class TC(nn.Module):
    """Exp(-theta * lag) with maxout after softmax. The row normalization cancels."""
    def __init__(self,d,h=8):
        super().__init__()
        self.h = h
        self.query = nn.Linear(d,d)
        self.key = nn.Linear(d,d)
        self.value = nn.Linear(d,d)
        self.theta = nn.Parameter(torch.linspace(-4.5,-1.5,h))
        self.out = nn.Sequential(nn.Linear(d,d),nn.Dropout(.2))
        self.pre, self.post = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ffn = ffn(d,.2)
        self.register_buffer('time',torch.arange(250).float())
        self.register_buffer('future',self.time[:,None]<self.time[None,:])

    def forward(self,query,key,value,keep,concept=False):
        b,t,d = key.shape
        def split(x):
            return x.view(x.size(0),x.size(1),self.h,-1).transpose(1,2)
        q,k,v = split(self.query(query)),split(self.key(key)),split(self.value(value))
        # Drop the -theta*t constant common to every key within each query.
        score = (q@k.transpose(-1,-2))/(q.size(-1)**.5)
        slope = .16*self.theta.sigmoid()
        score = score + slope[None,:,None,None]*self.time[:t]
        score = score.masked_fill(~keep[:,None,None,:],-torch.inf)
        if concept:
            # Query per concept, shared across time. One prefix scan replaces T separate attentions.
            weights = score.clamp_max(70.).exp()
            num = (weights[...,None]*v[:,:,None,:,:]).cumsum(dim=3)
            den = weights.cummax(dim=3).values.clamp_min(1.e-20)
            out = (num/den[...,None]).permute(0,3,2,1,4).reshape(b,t,query.size(1),d)
        else:
            score = score.masked_fill(self.future[:t,:t],-torch.inf)
            w = (score-score.amax(dim=-1,keepdim=True)).exp()
            out = (w@v).transpose(1,2).reshape(b,t,d)
        y = self.pre(query+self.out(out))
        return self.post(y+self.ffn(y))


class DSN(nn.Module):
    def __init__(self,n,items,d=64):
        super().__init__()
        self.skill = nn.Embedding(n,d)
        self.item = nn.Embedding(items,d,padding_idx=0)
        self.pos = nn.Embedding(250,d)
        self.response = nn.Embedding(2,d)
        self.concept = nn.Parameter(torch.randn(1,8,d)*.1)
        self.question = TC(d)
        self.understand = TC(d)
        self.knowledge = TC(d)
        self.mlp = nn.Sequential(nn.Linear(d*2,128),nn.ReLU(),nn.Dropout(.2),
                                 nn.Linear(128,64),nn.ReLU(),nn.Linear(64,1))

    def encode(self,question,answer,keep):
        base = question+self.pos.weight[:question.size(1)]
        q = self.question(base,base,base,keep)
        u = self.understand(q,q,base+self.response(answer),keep)
        z = self.knowledge(self.concept,q,u,keep,concept=True)
        alpha = (q[:,:,None]*z).sum(-1).softmax(-1)
        return (z*alpha[...,None]).sum(2)

    def predict(self,z,question):
        y = self.mlp(torch.cat([z[:,:-1],question[:,1:]],dim=-1)).squeeze(-1)
        return F.pad(y,(1,0))

    def forward(self,q,a,pid,mask):
        b,t = q.shape
        idx = torch.arange(t,device=a.device)[None,:]
        valid = idx <= (mask*idx).amax(1,keepdim=True)
        question = self.skill(q)+self.item(pid)
        z = self.encode(question,a,valid)
        logits = self.predict(z,question)
        if not self.training:
            return logits,0.
        # Half of windows use key deletion and half use disjoint adjacent swaps.
        # Never remove the only available key. Never score across a swapped boundary.
        delete = torch.rand(b,1,device=a.device)<.5
        chosen = torch.rand(b,t,device=a.device)<.2
        keep = valid & ~(delete & chosen & (idx>0))
        parity = torch.randint(0,2,(b,1),device=a.device)
        start = ~delete & chosen & (idx%2==parity) & (idx+1<valid.sum(1,keepdim=True))
        end = F.pad(start[:,:-1],(1,0))
        src = idx+start.long()-end.long()
        aug = self.encode(question.gather(1,src[...,None].expand_as(question)),a.gather(1,src),keep)
        alt = self.predict(aug,question)
        use = mask & ~end
        # Cosine similarity on two-class response distributions, temperature 0.5.
        def dist(x):
            p = x.sigmoid()
            return torch.stack([1-p,p],dim=-1)
        consistency = (1-F.cosine_similarity(dist(logits),dist(alt),dim=-1))/.5
        other = F.binary_cross_entropy_with_logits(alt,a.float(),reduction='none')
        base = F.binary_cross_entropy_with_logits(logits,a.float(),reduction='none')
        objective = .5*((other+consistency)*use).sum()/use.sum().clamp_min(1)
        # The shared runner separately adds one full unaugmented BCE.
        return logits,objective-.5*(base*mask).sum()/mask.sum()
