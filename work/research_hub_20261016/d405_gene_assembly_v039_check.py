"""Exact gene-order/value and gradient repair check, no images/RNA/model fit."""
from types import SimpleNamespace
import hashlib,json
from pathlib import Path
import torch
from work.research_hub_20261016.d405_overlap_model_v039 import OverlapPredictor
torch.set_default_dtype(torch.float64);torch.manual_seed(13538)
N,K,G=5,8,23;A=(17,3,11,0);B=tuple(i for i in range(G) if i not in A)
rawp=torch.randn(N,K,requires_grad=True);rawaux=torch.randn(K,len(A),requires_grad=True)
rawrate=torch.randn(K,len(B),requires_grad=True);d=torch.rand(N)+1
logp=rawp.log_softmax(1);auxlog=rawaux.log_softmax(1);f=torch.empty(N,1)
owner=SimpleNamespace(A=A,B=B,panel=tuple(map(str,range(G))),config=SimpleNamespace(gene_block=4),
    auxiliary_logprob=lambda:auxlog,state_logrates=lambda a,b:rawrate[:,a:b])
new=OverlapPredictor.native_from_maps(owner,f,logp,d)
aux=d[:,None]*(logp.exp()@auxlog.exp())
target=torch.cat([logp.exp()@rawrate[:,g:g+4].exp() for g in range(0,len(B),4)],1)
cols={g:aux[:,j] for j,g in enumerate(A)};cols.update({g:target[:,j] for j,g in enumerate(B)})
old=torch.stack([cols[g] for g in range(G)],1)
adj=torch.randn(N,G)
gn=torch.autograd.grad((new*adj).sum(),(rawp,rawaux,rawrate),retain_graph=True)
go=torch.autograd.grad((old*adj).sum(),(rawp,rawaux,rawrate))
errors=[float((a-b).abs().max()) for a,b in zip(gn,go)]
result=dict(scope='constructed tensor assembly only; no resource/scientific claim',
    source_sha256=hashlib.sha256(Path('work/research_hub_20261016/d405_overlap_model_v039.py').read_bytes()).hexdigest(),
    original_gene_order_value_bitwise_identical=torch.equal(new,old),gradient_max_errors=errors,
    passed=torch.equal(new,old) and max(errors)<1e-12)
Path(__file__).with_name('d405_gene_assembly_v039_result.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
if not result['passed']:raise SystemExit(1)
