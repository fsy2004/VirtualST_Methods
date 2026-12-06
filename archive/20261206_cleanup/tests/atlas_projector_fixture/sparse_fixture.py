"""Exercise the server-style spot × feature CSR mask on native STNet counts."""
import json
from fixture_inputs import DATA,ROOT,ST,HERE
from virtualst.data.e3_mask import read_allowed_csr
from scipy import sparse
import numpy as np
import pandas as pd

sid="BC23209_C1"
table=pd.read_csv(ROOT/ST["raw_dir"]/(sid+"_stdata.tsv.gz"),sep="\t",index_col=0,nrows=12)
held={"ENSG00000001630","ENSG00000004059","ENSG00000000003"}
raw=sparse.csr_matrix(table.to_numpy(dtype=np.int64))
labels=table.columns.tolist()
members,a,d=read_allowed_csr(raw,labels,held,{})
changing=[i for i,g in enumerate(labels) if any(k in g for k in held)]
mutant=raw.tolil(copy=True)
names=labels.copy(); cross={}
import re
for i in changing:
    mutant[:,i]=123456
    names[i]="replacement_probe_"+str(i)
    cross[names[i]]=set(re.findall(r"ENSG\d+",labels[i]))
bm,b,bd=read_allowed_csr(mutant.tocsr(),names,held,cross)
assert members==bm and (a!=b).nnz==0 and np.array_equal(d,bd)
allowed=next(i for i,v in enumerate(labels) if v not in held and v.startswith("ENSG"))
mutant[0,allowed]=int(mutant[0,allowed])+7
_,_,e=read_allowed_csr(mutant.tocsr(),names,held,cross)
assert e[0]-bd[0]==7 and np.array_equal(e[1:],bd[1:])
try:
    read_allowed_csr(mutant.tocsr(),names,held,{})
except ValueError as err:
    assert "Unresolved feature" in str(err)
else:
    raise AssertionError("Unregistered aliases must fail closed")
report=dict(section=sid,rows=raw.shape[0],original_slots=raw.shape[1],masked_slots=len(changing),
            held_aliases=[labels[i] for i in changing],exposure_discrepancy=0,
            permitted_positive_control_depth_change=int(e[0]-bd[0]),unregistered_alias_rejected=True)
(HERE/"sparse_receipt.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report))
