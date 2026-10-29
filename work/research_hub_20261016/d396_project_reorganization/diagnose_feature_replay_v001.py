"""One small invented CUDA discriminator for actual encoder neighbor replay."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'src'))
import torch
from virtualst.native_image_learning.encoder import ImageEvidenceEncoder

torch.manual_seed(710)
x=torch.randn(24,64,device='cuda',dtype=torch.float32,requires_grad=True)
edges=[(i,j) for i in range(24) for j in range(i+1,24) if min(j-i,24-(j-i))<=4]
g=SimpleNamespace(edge_index=torch.tensor(edges,device='cuda').T,
                  edge_weight=torch.ones(len(edges),device='cuda'))
owner=SimpleNamespace(context_neighbor=torch.nn.Identity(),work={'graph_directed_edge_visits':0})
records=[]
for deterministic in (False,True):
    torch.use_deterministic_algorithms(deterministic)
    outputs=[ImageEvidenceEncoder._neighbors(owner,x,g,positional=False).detach() for _ in range(64)]
    differences=[float((y-outputs[0]).abs().max()) for y in outputs]
    records.append(dict(deterministic_algorithms=deterministic,repeats=64,
                        unequal_replays=sum(v!=0 for v in differences),max_absolute_difference=max(differences)))
torch.cuda.synchronize()
record=dict(scope='INVENTED_OPERATOR_ONLY_NO_EFFICACY',operation='actual ImageEvidenceEncoder._neighbors',
            source_sha256=hashlib.sha256((root/'src/virtualst/native_image_learning/encoder.py').read_bytes()).hexdigest(),
            runtime_torch=str(torch.__version__),records=records,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),real_inputs_read=False)
with Path(__file__).with_suffix('.json').open('x',encoding='utf-8') as stream:
    json.dump(record,stream,indent=2)
print(json.dumps(record))
