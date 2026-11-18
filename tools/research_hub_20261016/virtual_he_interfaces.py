"""Exchange of inferred gene budgets across face-sharing H compartments."""
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class RegionInterfaces:
    donor: Tensor
    recipient: Tensor
    open_length: Tensor
    area: Tensor

    @classmethod
    def from_grid(cls, component, count, tissue, permeability, spacing):
        """Accumulate physical interface length times transmission, once per face."""
        ids=component.flatten()
        inside=ids>=0
        area=permeability.new_zeros(count).index_add(
            0,ids[inside],tissue.flatten()[inside].to(permeability)*spacing**2)
        keys, lengths = [], []
        for left,right,p,q in ((component[:,:-1],component[:,1:],permeability[:,:-1],permeability[:,1:]),
                               (component[:-1,:],component[1:,:],permeability[:-1,:],permeability[1:,:])):
            valid=(left>=0)&(right>=0)&(left!=right)
            keys.append(torch.minimum(left[valid],right[valid])*count
                        +torch.maximum(left[valid],right[valid]))
            lengths.append(torch.minimum(p[valid],q[valid])*spacing)
        values=torch.cat(lengths)
        pairs,index=torch.cat(keys).unique(sorted=True,return_inverse=True)
        length=values.new_zeros(len(pairs)).index_add(0,index,values)
        left=pairs//count if count else pairs
        right=pairs%count if count else pairs
        return cls(torch.cat((left,right)),torch.cat((right,left)),length.repeat(2),area)

    def exchange(self, target, raw, reach_um):
        """One simultaneous transfer, with per-gene donor and recipient limits."""
        supply=(target-raw).clamp_min(0)
        demand=(raw-target).clamp_min(0)
        i,j=self.donor,self.recipient
        send_density=supply[i]/self.area[i,None]
        need_density=demand[j]/self.area[j,None]
        proposed=(reach_um*self.open_length[:,None])*torch.minimum(send_density,need_density)
        outgoing=torch.zeros_like(target).index_add(0,i,proposed)
        incoming=torch.zeros_like(target).index_add(0,j,proposed)
        send_limit=(supply/torch.where(outgoing>0,outgoing,1.)).clamp(max=1)
        receive_limit=(demand/torch.where(incoming>0,incoming,1.)).clamp(max=1)
        flow=proposed*torch.minimum(send_limit[i],receive_limit[j])
        updated=target-torch.zeros_like(target).index_add(0,i,flow)+torch.zeros_like(target).index_add(0,j,flow)
        return updated,flow
