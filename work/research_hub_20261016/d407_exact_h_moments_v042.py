"""Exact frozen-q H objective/gradient using cached H and sufficient moments.
No fitting/input IO at import. Same FP64 objective, source weights and penalties.
"""
import torch

class CompiledH:
    def __init__(self,C,fields,spec,trees):
        self.C=C;self.spec=spec;self.parts=[]
        self.center=C.centered_identity(spec.states)
        for f,topologies in zip(fields,trees):
            h=f.h;X=torch.cat((h.x.detach(),torch.ones(len(h.ids),1,dtype=torch.float64)),1).clone()
            distances=torch.cdist(h.positions,h.positions);positive=torch.where(distances>0,distances,torch.full_like(distances,float('inf')))
            nearest=positive.min(1).values;nearest=nearest[torch.isfinite(nearest)];pitch=nearest.median() if len(nearest) else X.new_tensor(1.)
            rows=[]
            for edges in topologies:
                features=[]
                for i,j in edges:
                    d=(h.positions[i]-h.positions[j]).square().sum().sqrt()/(pitch*spec.edge_length);decay=torch.exp(-d)
                    features.append(torch.stack((decay,decay*d,decay*torch.tanh((h.x[i]-h.x[j]).abs().mean()))))
                rows.append((edges,torch.stack(features) if features else X.new_empty((0,3))))
            self.parts.append((X,rows))

    @torch.no_grad()
    def evaluate(self,theta,stats,weights,budget=None,gradient=True):
        C=self.C;spec=self.spec;K=spec.states
        if budget:
            budget.tick('surrogate_value_calls')
            if gradient:budget.tick('surrogate_gradient_calls')
        value=C.theta_penalty(theta,spec);alpha=torch.softmax(theta['mix'],0);gs=None
        if gradient:
            gs=dict(unary=2*spec.theta_ridge*theta['unary']/theta['unary'].numel(),mix=2*spec.theta_ridge*theta['mix']/theta['mix'].numel(),edge=torch.zeros_like(theta['edge']))
            if K>1:
                gs['edge']=2*spec.theta_ridge*theta['edge']/(theta['edge'].numel() if spec.interaction_family=='potts' else 3*(K-1))
                if spec.interaction_family!='potts':gs['edge']+=2*spec.interaction_residual_ridge*C.interaction_residual(theta['edge'])/(3*(K-1))
        if gradient:self.last_prior_nodes=[]
        for (X,rows),moments,weight in zip(self.parts,stats,weights):
            field_prior=[]
            unary=X@theta['unary']
            if budget:budget.tick('prior_tree_inferences',len(rows))
            mass_sum=sum(m['mass'] for m in moments)
            if gradient:gs['mix']+=weight*(mass_sum*alpha-torch.stack([m['mass'] for m in moments]))
            for r,((edges,F),mom) in enumerate(zip(rows,moments)):
                pair=(F@theta['edge'])[:,None,None]*self.center[None] if spec.interaction_family=='potts' else torch.einsum('eh,hkl->ekl',F,theta['edge'])
                part=C.tree_sum_product(unary,pair,edges)
                if gradient:field_prior.append(part['nodes'].detach())
                value=value+weight*(mom['mass']*(part['logZ']-alpha[r].log())-(mom['nodes']*unary).sum()-(mom['pairs']*pair).sum())
                if gradient:
                    gs['unary']+=weight*(X.T@(mom['mass']*part['nodes']-mom['nodes']))
                    diff=mom['mass']*part['edges']-mom['pairs']
                    if spec.interaction_family=='potts':gs['edge']+=weight*(F.T@(diff*self.center[None]).sum((1,2)))
                    else:gs['edge']+=weight*torch.einsum('eh,ekl->hkl',F,diff)
            if gradient:self.last_prior_nodes.append(field_prior)
        if not torch.isfinite(value) or (gradient and any(not torch.isfinite(v).all() for v in gs.values())):raise FloatingPointError('exact H moments')
        return value,gs
