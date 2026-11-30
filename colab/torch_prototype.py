"""PyTorch architecture port for Colab; not an MLX checkpoint converter."""
from dataclasses import dataclass, asdict
import json
import math
from pathlib import Path
import random
import time
import torch
from torch import nn
from torch.nn import functional as F
from data import encode, decode, synthetic, PAD, MASK, SEP, EOS

@dataclass
class Config:
    width: int = 128
    heads: int = 4
    max_length: int = 64
    loops: int = 4
    vocab: int = 260

class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads = c.heads
        self.norm1, self.norm2 = nn.LayerNorm(c.width), nn.LayerNorm(c.width)
        self.q, self.k, self.v, self.o = [nn.Linear(c.width,c.width,bias=False) for _ in range(4)]
        self.up, self.down = nn.Linear(c.width,4*c.width), nn.Linear(4*c.width,c.width)
    def forward(self, x, mask):
        z = self.norm1(x)
        b,n,d = z.shape
        def heads(layer):
            return layer(z).view(b,n,self.heads,d//self.heads).transpose(1,2)
        a = F.scaled_dot_product_attention(heads(self.q),heads(self.k),heads(self.v),attn_mask=mask)
        x = x + self.o(a.transpose(1,2).reshape(b,n,d))
        return x + self.down(F.gelu(self.up(self.norm2(x))))

class ResearchModel(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.config=c
        self.tokens=nn.Embedding(c.vocab,c.width)
        self.positions=nn.Embedding(c.max_length,c.width)
        self.modality=nn.Embedding(3,c.width)
        self.image_adapter=nn.Linear(48,c.width)
        self.audio_adapter=nn.Linear(32,c.width)
        self.prelude,self.core,self.coda=Block(c),Block(c),Block(c)
        self.norm=nn.LayerNorm(c.width)
        self.output=nn.Linear(c.width,c.vocab)
        self.controller=nn.Linear(c.width,1)
    def forward(self,ids,loops=None,adaptive=False,threshold=.8,image=None,audio=None,return_states=False):
        c=self.config
        depth=c.loops if loops is None else loops
        if depth<1: raise ValueError('loops must be positive')
        text=self.tokens(ids)+self.modality.weight[0]
        streams=[]
        if image is not None: streams.append(self.image_adapter(image)+self.modality.weight[1])
        if audio is not None: streams.append(self.audio_adapter(audio)+self.modality.weight[2])
        prefix=sum(s.shape[1] for s in streams)
        x=torch.cat(streams+[text],dim=1) if streams else text
        if x.shape[1]>c.max_length: raise ValueError('Context limit exceeded')
        x=x+self.positions(torch.arange(x.shape[1],device=ids.device))
        valid=ids!=PAD
        if prefix: valid=torch.cat([torch.ones((ids.shape[0],prefix),device=ids.device,dtype=torch.bool),valid],dim=1)
        mask=torch.where(valid[:,None,None,:],0.,-1e9)
        x=self.prelude(x,mask)
        outputs,qualities,states=[],[],[]
        answer=(ids==MASK).float()
        for t in range(depth):
            x=self.core(x,mask)
            z=self.norm(self.coda(x,mask))[:,prefix:]
            outputs.append(self.output(z))
            pooled=(z*answer[...,None]).sum(1)/answer.sum(1,keepdim=True).clamp_min(1)
            q=self.controller(pooled).sigmoid().squeeze(-1)
            qualities.append(q)
            if return_states: states.append(x)
            if adaptive and t>=1 and q.min().item()>=threshold: break
        return (outputs,qualities,states) if return_states else (outputs,qualities)

def make_batch(rows,c,rng,device):
    inputs,labels,masks=[],[],[]
    for row in rows:
        prompt,target=encode(row['prompt'])+[SEP],encode(row['answer'])+[EOS]
        if len(prompt)+len(target)>c.max_length: raise ValueError('Training example too long')
        rate=rng.uniform(.15,1)
        selected=[rng.random()<rate for _ in target]
        selected[rng.randrange(len(target))]=True
        pad=c.max_length-len(prompt)-len(target)
        inputs.append(prompt+[MASK if m else t for t,m in zip(target,selected)]+[PAD]*pad)
        labels.append([PAD]*len(prompt)+target+[PAD]*pad)
        masks.append([0]*len(prompt)+list(map(int,selected))+[0]*pad)
    return (torch.tensor(inputs,device=device),torch.tensor(labels,device=device),torch.tensor(masks,dtype=torch.float32,device=device))

def loss_fn(model,x,y,mask):
    outputs,qualities=model(x)
    total=x.new_zeros((),dtype=torch.float32)
    for logits,q in zip(outputs,qualities):
        ce=F.cross_entropy(logits.transpose(1,2),y,reduction='none')
        accuracy=((logits.argmax(-1)==y)*mask).sum(1)/mask.sum(1).clamp_min(1)
        total=total+(ce*mask).sum()/mask.sum().clamp_min(1)+.1*((q-accuracy.detach())**2).mean()
    return total/len(outputs)

@torch.no_grad()
def generate(model,prompt,length=2,steps=2,loops=None,adaptive=False):
    if min(length,steps)<1: raise ValueError('Positive length and steps required')
    model.eval()
    device=next(model.parameters()).device
    context=encode(prompt)+[SEP]
    if len(context)+length>model.config.max_length: raise ValueError('Prompt too long')
    tokens=[MASK]*length
    trace=[]
    passes=min(steps,length)
    for t in range(passes):
        outputs,q=model(torch.tensor([context+tokens],device=device),loops=loops,adaptive=adaptive)
        scores=outputs[-1][0,len(context):].clone()
        scores[:,256:259]=-1e9
        probabilities=scores.softmax(-1)
        confidence,pred=probabilities.max(-1)
        confidence,pred=confidence.tolist(),pred.tolist()
        remaining=[i for i,v in enumerate(tokens) if v==MASK]
        n=max(1,math.ceil(len(remaining)/(passes-t)))
        for i in sorted(remaining,key=lambda i:confidence[i],reverse=True)[:n]: tokens[i]=pred[i]
        trace.append({'pass':t+1,'loops':len(outputs),'quality':q[-1].item(),'remaining_masks':tokens.count(MASK)})
    return decode(tokens),trace

def split_rows(train_size=4000,test_size=200):
    train=synthetic(train_size,73001)
    forbidden={r['prompt'] for r in train}
    test=[]
    for r in synthetic(test_size*2,73002):
        if r['prompt'] not in forbidden:
            test.append(r); forbidden.add(r['prompt'])
            if len(test)==test_size: break
    assert len(test)==test_size
    return train,test

def evaluate(model,rows,depths=(1,2,4,8)):
    results=[]
    for depth in depths:
        start=time.perf_counter()
        correct=0
        for row in rows:
            pred,_=generate(model,row['prompt'],loops=depth)
            correct+=pred==row['answer']
        results.append({'loops':depth,'n':len(rows),'correct':correct,'exact_match':correct/len(rows),'mean_latency_ms':(time.perf_counter()-start)*1000/len(rows),'beyond_training_depth':depth>model.config.loops})
    return results

def train_experiment(steps=200,seconds=60,batch_size=32,seed=7,config=None,out='colab_results'):
    if steps<1 or seconds<=0: raise ValueError('Positive steps and seconds required')
    random.seed(seed); torch.manual_seed(seed)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    c=config or Config()
    model=ResearchModel(c).to(device)
    train,test=split_rows()
    rng=random.Random(seed)
    opt=torch.optim.AdamW(model.parameters(),lr=5e-4)
    logs=[]
    start=time.perf_counter()
    for step in range(steps):
        model.train()
        x,y,m=make_batch(rng.choices(train,k=batch_size),c,rng,device)
        opt.zero_grad(set_to_none=True)
        loss=loss_fn(model,x,y,m)
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        if device.type=='cuda': torch.cuda.synchronize()
        if step==0 or (step+1)%50==0: logs.append({'step':step+1,'loss':loss.item(),'seconds':time.perf_counter()-start}); print(logs[-1],flush=True)
        if time.perf_counter()-start>=seconds: break
    training_seconds=time.perf_counter()-start
    destination=Path(out); destination.mkdir(parents=True,exist_ok=True)
    torch.save({'state_dict':model.state_dict(),'config':asdict(c),'seed':seed},destination/'weights.pt')
    result={'backend':'pytorch','torch':torch.__version__,'device':str(device),'gpu':torch.cuda.get_device_name() if device.type=='cuda' else None,'seed':seed,'parameters':sum(p.numel() for p in model.parameters()),'steps':step+1,'training_seconds':training_seconds,'training_logs':logs,'test':evaluate(model,test),'limitations':['Separate architecture port; no numerical equivalence or checkpoint conversion to MLX established.','Inference above trained loop count is extrapolation.','No JGAR experiment has been run by this notebook.']}
    (destination/'results.json').write_text(json.dumps(result,indent=2))
    return model,result
