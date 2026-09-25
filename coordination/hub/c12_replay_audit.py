"""Independent C12 native-array audit; never imports the tested planner.

Pure replay functions. The hub adapts saved record keys explicitly at integration.
No context generation, fitting, optimization, or new scientific seed is used.
"""
from fractions import Fraction
import math
import numpy as np

EPSILONS = {"0.02": Fraction(1, 50), "0.05": Fraction(1, 20),
            "0.10": Fraction(1, 10), "0.20": Fraction(1, 5)}

def tree_bounds(m):
    nodes = set()
    def visit(box, depth):
        nodes.add(box)
        x0, x1, y0, y1 = box
        if x1-x0 == 1 and y1-y0 == 1:
            return
        if depth % 2 == 0:
            mid = (x0+x1)//2
            visit((x0,mid,y0,y1),depth+1)
            visit((mid,x1,y0,y1),depth+1)
        else:
            mid = (y0+y1)//2
            visit((x0,x1,y0,mid),depth+1)
            visit((x0,x1,mid,y1),depth+1)
    if not isinstance(m, int) or m < 1 or m & (m-1):
        raise ValueError('m must be a power of two')
    visit((0,m,0,m),0)
    return nodes

def replay_report(y, mass_num, mass_den, m, selected, epsilon):
    """selected: sequence of {'bounds':[x0,x1,y0,y1], 'kind':'C'|'H'|'CH'}.

    Return integer-mass exact expected utility/risk and independently evaluated
    native truth. Input expression must be the actual saved [world,support,gene].
    """
    y = np.asarray(y)
    weights = np.asarray(mass_num)
    assert y.ndim == 3 and y.shape[1:] == (2*m*m,2)
    assert np.isfinite(y).all() and np.all(y > 0)
    assert weights.shape == (len(y),) and np.issubdtype(weights.dtype,np.integer)
    assert isinstance(mass_den, int) and mass_den > 0
    assert all(int(w)>=0 for w in weights) and sum(map(int, weights)) == mass_den
    allowed = tree_bounds(m)
    selected_boxes=[]
    supports=set()
    truths=[]
    kinds=[]
    nonleaf=[]
    for option in selected:
        box=tuple(map(int,option['bounds']))
        kind=option['kind']
        assert box in allowed and kind in ('C','H','CH')
        x0,x1,y0,y1=box
        for other in selected_boxes:
            a,b,c,d=other
            # Antichain tree regions are disjoint; an overlap is invalid.
            assert x1<=a or b<=x0 or y1<=c or d<=y0
        selected_boxes.append(box)
        pairs=np.array([x*m+v for x in range(x0,x1) for v in range(y0,y1)],dtype=int)
        top=2*pairs; bottom=top+1
        support=np.concatenate((top,bottom))
        supports.update(map(int,support))
        if kind in ('C','CH'):
            value=y[:,top,0].mean(axis=1)-y[:,bottom,0].mean(axis=1)
            truths.append(value>Fraction(5,4));kinds.append('C');nonleaf.append(len(pairs)>1)
        if kind in ('H','CH'):
            values=y[:,support,1]
            mean=values.mean(axis=1,keepdims=True)
            variance=((values-mean)**2).mean(axis=1)
            truths.append(variance>Fraction(37,32));kinds.append('H');nonleaf.append(len(pairs)>1)
    truth=np.stack(truths,axis=1) if truths else np.ones((len(y),0),dtype=bool)
    assert truth[0].all(), 'Nominal common consistency witness failed'
    bad=~truth.all(axis=1)
    fail_mask=sum(1<<s for s,is_bad in enumerate(bad) if is_bad)
    risk_num=sum(int(w) for w,is_bad in zip(weights,bad) if is_bad)
    utility_num=sum(int(w)*int(row.sum()) for w,row in zip(weights,truth))
    by_kind={q:sum(int(w)*sum(bool(t) for t,k in zip(row,kinds) if k==q)
                   for w,row in zip(weights,truth)) for q in ('C','H')}
    nonleaf_num=sum(int(w)*sum(bool(t) for t,nl in zip(row,nonleaf) if nl)
                    for w,row in zip(weights,truth))
    eps=epsilon if isinstance(epsilon,Fraction) else Fraction(str(epsilon))
    assert len(supports)<=m*m//2, 'Physical union cost exceeded B'
    assert risk_num*eps.denominator<=eps.numerator*mass_den, 'Exact risk exceeds epsilon'
    return dict(utility_num=utility_num,risk_num=risk_num,denominator=mass_den,
                cost=len(supports),support_ids=sorted(supports),fail_mask=fail_mask,
                question_count=len(kinds),utility_num_by_kind=by_kind,
                nonleaf_utility_num=nonleaf_num,
                expected_false_num=len(kinds)*mass_den-utility_num)

def exact_signflip(differences):
    """Frozen C12 zero-location test; symmetry is an assumption, not inferred."""
    values=[d if isinstance(d,Fraction) else Fraction(str(d)) for d in differences]
    assert len(values)==8
    observed=sum(values)
    exceed=0
    for mask in range(256):
        statistic=sum(value if mask&(1<<i) else -value for i,value in enumerate(values))
        exceed += statistic>=observed
    return dict(numerator=exceed,denominator=256,
                pass_bonferroni_3=(exceed*60<=256),
                mean=str(observed/8),minimum=str(min(values)),maximum=str(max(values)))
