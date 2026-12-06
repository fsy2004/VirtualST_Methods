"""Reload the complete bound head with access to assay files interdicted."""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

here=Path(sys.argv[1]).resolve()
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/"src"))
from virtualst.models.atlas_projector import CandidateArm

def deny_assays(event,args):
    if event=="open" and isinstance(args[0],str):
        path=Path(args[0]).resolve()
        if (root/"data") in path.parents or path.suffix in {".tsv",".gz",".npy",".npz",".h5ad"}:
            raise PermissionError(f"RNA and original feature mounts are disabled: {path}")

sys.addaudithook(deny_assays)
torch.set_num_threads(3)
a=torch.load(here/"fitted_payload.pt",weights_only=True)
model=CandidateArm(a["z"].shape[1],states=a["bank"].shape[0], programs=a["phi"].shape[0])
model.load_state_dict(a["weights"])
model.bind(a["bank"],a["phi"],a["denom"])
model.eval()
torch.save(model.predict_slide(SimpleNamespace(z=a["z"])),here/"reload_predictions.pt")
