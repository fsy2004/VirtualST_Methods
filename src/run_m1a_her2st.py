"""Finite role-separated adaptive HER2ST M1-A comparison.

No source acquisition, encoder tuning, target-RNA image features or patient
calibration. A root-frozen card is required before any expression values.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import psutil
from threadpoolctl import threadpool_limits

from src import m1_relational_field as mf
from src.m1_her2st_geometry import SECTIONS, load_geometry
from src.m1_her2st_encoder import ROOT, digest
from src.m1_her2st_data import read_truth, measured_reports, thinning_repeat_tolerance

W = np.array([.5, .5])
FAMILIES = ("ZERO_REPORT", "MORPH_COMPOSITION", "RIDGE", "CGL",
            "REPORT_WEIGHTED_NODE", "REPORT_WEIGHTED_CONTEXTUAL_NODE",
            "A_REPORT_RELATIONAL", "SAME_H_NATIVE", "SAME_H_CENTERED",
            "B_RAW_REPORT", "CONTEXTUAL_PROGRAM_NODE", "CONTEXTUAL_DIRECT_REPORT",
            "COAST_RAW_EDGE_NATIVE")


def configs():
    return {f: ([{}] if f == "ZERO_REPORT" else [{"ridge": v} for v in (.1,1.,10.)]
                if f == "MORPH_COMPOSITION" else list(mf.prospective_config_grid(f))) for f in FAMILIES}


def json_dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def load_image_inputs():
    receipt = json.loads((ROOT / "work/m1_encoder_full_v001/receipt.json").read_text())
    entries = {x["section"]: x for x in receipt["sections"]}
    images, graphs, geometry, banks, morphology = {}, {}, {}, {}, {}
    classes = ("invasive cancer", "connective tissue", "cancer in situ", "breast glands", "adipose tissue", "immune infiltrate", "undetermined")
    for s in SECTIONS:
        g = load_geometry(ROOT, s)
        path = ROOT / entries[s]["array_path"]
        if digest(path) != entries[s]["array_sha256"]:
            raise ValueError("encoder array hash mismatch")
        with np.load(path, allow_pickle=False) as array:
            if list(array["spot_ids"]) != g["spot_ids"] or not np.allclose(array["pixel_xy"], g["pixel_xy"], atol=1e-12):
                raise ValueError("image/selection coordinate ordering mismatch")
            x = array["embeddings"].astype(float)
        neighbor = x.copy()
        totals = np.ones(len(x))
        labels = np.asarray(g["compartments"])
        onehot = np.column_stack([labels == k for k in classes]).astype(float)
        composition = onehot.copy()
        for i, j in g["cardinal_edges"]:
            neighbor[i] += x[j]; neighbor[j] += x[i]
            composition[i] += onehot[j]; composition[j] += onehot[i]
            totals[i] += 1; totals[j] += 1
        neighbor /= totals[:, None]
        composition /= totals[:, None]
        # All operands are lawful histology labels/geometry; no RNA reference.
        morphology[s] = np.column_stack((np.ones(len(x)),onehot,composition,
                                          (onehot[:,:,None]*composition[:,None,:]).reshape(len(x),-1)))
        images[s] = mf.ImageSites(s, x, neighbor, g["grid_xy"])
        graphs[s] = mf.GraphSupport(len(x),g["edges"],g["omega"],normalize_degree=False)
        available = g["query_truth_available"]
        q = [d for d, keep in zip(g["query_definitions"],available) if keep]
        family_weights = np.array([1/sum(z["family"]==d["family"] for z in q) for d in q])
        banks[s] = mf.ReportBank(g["query_gamma"][available],family_weights)
        geometry[s] = g
    return images,graphs,banks,geometry,morphology


def make_pool(fit, tune, evaluation, images, graphs, banks, truth, morphology):
    if hasattr(mf,"clear_ridge_cache"):
        mf.clear_ridge_cache()
    roles = mf.RoleMetadata(tuple(fit),tuple(tune),tuple(evaluation))
    fmap = mf.FittedImageMap.fit([images[s] for s in fit],[graphs[s] for s in fit],roles)
    prepared = {}
    for rho, capacity in ((1.,"full"),(.1,"full"),(1.,"small")):
        prepared[(rho,capacity)] = {s:mf.prepare_slide(images[s],graphs[s],banks[s],fmap,rho=rho,capacity=capacity) for s in SECTIONS}
    # Morphology interaction columns are bounded fixed features; fit-only scale.
    raw = np.vstack([morphology[s] for s in fit])
    weights = mf.patient_equal_row_weights([s for s in fit for _ in morphology[s]])
    mean = weights @ raw
    std = np.sqrt(weights @ ((raw-mean)**2)); std[std<1e-12]=1
    mean[0]=0;std[0]=1
    morph = {s:(morphology[s]-mean)/std for s in SECTIONS}
    # The annotations underlying A's graph are explicit matched input rights.
    # Share their composition dictionary with F0 and all node/report controls.
    for key,slides in prepared.items():
        for s,ps in slides.items():
            dictionary=morph[s][:,1:]
            slides[s]=replace(ps,node_basic=np.column_stack((ps.node_basic,dictionary)),
                              node_contextual=np.column_stack((ps.node_contextual,dictionary)),
                              direct_report=np.column_stack((ps.direct_report,ps.operator@dictionary)))
    supervision = {s:mf.NativeSupervision(s,truth[s]["expression"][:,:2]) for s in fit}
    p = prepared[(1.,"full")]
    f0coef = mf.fit_native_field([p[s] for s in fit],[supervision[s] for s in fit],roles,ridge=1.)
    baselines = {s:mf.predict_native_field(p[s],f0coef) for s in SECTIONS}
    return dict(roles=roles,fit=fit,prepared=prepared,supervision=supervision,baselines=baselines,morph=morph)


def fit_predict(pool, family, config, target, save_dir=None):
    rho, capacity = config.get("rho",1.),config.get("capacity","full")
    p = pool["prepared"][(rho,capacity)]
    fit, roles = pool["fit"],pool["roles"]
    train, y = [p[s] for s in fit],[pool["supervision"][s] for s in fit]
    base = [pool["baselines"][s] for s in fit]
    def save(**arrays):
        if save_dir is not None:
            directory=Path(save_dir);directory.mkdir(parents=True,exist_ok=True)
            path=directory/f"{family}.npz"
            if path.exists():raise FileExistsError(path)
            np.savez_compressed(path,**arrays)
    if family == "ZERO_REPORT":
        return np.zeros(len(p[target].operator))
    if family == "MORPH_COMPOSITION":
        xd,yt,groups=[],[],[]
        for s in fit:
            yy=pool["supervision"][s]
            observed=yy.observed_mask
            xd.append(pool["morph"][s][observed]);yt.append(yy.expression[observed]);groups.extend([s]*int(observed.sum()))
        coef=mf.fit_weighted_multioutput_ridge(np.vstack(xd),np.vstack(yt),mf.patient_equal_row_weights(groups),config["ridge"])
        field=pool["morph"][target]@coef
        save(coefficients=coef,native_field=field)
        return p[target].operator @ field @ W
    if family in ("RIDGE","CGL"):
        coef=mf.fit_native_field(train,y,roles,ridge=config["ridge"],centered_weight=config.get("centered_weight",0.))
        field=mf.predict_native_field(p[target],coef)
        save(coefficients=coef,native_field=field)
        return p[target].operator @ field @ W
    if family in ("SAME_H_NATIVE","SAME_H_CENTERED"):
        coef=mf.fit_same_h_native(train,y,base,roles,ridge=config["ridge"],centered_weight=1. if family=="SAME_H_CENTERED" else 0.)
        field=mf.residual_field(pool["baselines"][target],p[target].integrated,coef)
        save(coefficients=coef,native_field=field)
        return p[target].operator @ field @ W
    if family=="CONTEXTUAL_PROGRAM_NODE":
        coef=mf.fit_contextual_program(train,y,roles,W,config["ridge"])
        save(coefficients=coef,native_program=p[target].node_contextual@coef)
        return mf.predict_contextual_program(p[target],coef)
    if family=="COAST_RAW_EDGE_NATIVE":
        fitted=mf.fit_coast_matched(train,y,roles,W,config["ridge"],edge_weight=config["edge_weight"])
        save(node_coefficients=fitted.node_coefficients,edge_coefficients=fitted.edge_coefficients)
        return mf.predict_coast_matched(p[target],fitted) @ W
    coef=mf.fit_report_residual(train,y,base,roles,W,config["ridge"],family=family,
                                native_weight=config.get("native_weight",0.),centered_weight=config.get("centered_weight",0.))
    panel_prediction=mf.predict_report_residual(p[target],pool["baselines"][target],coef,family=family)
    if family=="A_REPORT_RELATIONAL":
        field=mf.residual_field(pool["baselines"][target],p[target].integrated,coef)
        np.testing.assert_allclose(p[target].operator@field,panel_prediction,rtol=1e-10,atol=1e-10)
        save(coefficients=coef,native_field=field,baseline=pool["baselines"][target])
    elif family in ("REPORT_WEIGHTED_NODE","REPORT_WEIGHTED_CONTEXTUAL_NODE"):
        design=p[target].node_basic if family=="REPORT_WEIGHTED_NODE" else p[target].node_contextual
        field=pool["baselines"][target]+design@coef
        np.testing.assert_allclose(p[target].operator@field,panel_prediction,rtol=1e-10,atol=1e-10)
        save(coefficients=coef,native_field=field)
    else:
        save(coefficients=coef,baseline=pool["baselines"][target],report_predictions=panel_prediction)
    return panel_prediction @ W


def report_action(pred, measured, delta):
    if not np.isfinite(measured): return "unavailable"
    if abs(pred)<=delta:return "abstain"
    if abs(measured)>delta and np.sign(pred)==np.sign(measured) and abs(pred-measured)<=delta:return "correct"
    return "wrong"


def run(card_path):
    start,cpu=time.perf_counter(),time.process_time()
    card=json.loads(Path(card_path).read_text())
    if card.get("status")!="FROZEN_BEFORE_RNA" or card["configs"]!=configs():raise ValueError("card/grid mismatch")
    for filename,expected in card["source_hashes"].items():
        if digest(ROOT/filename)!=expected:raise ValueError(f"lock mismatch {filename}")
    out=ROOT/card["output_dir"];out.mkdir(parents=True,exist_ok=True)
    lock=out/"invocation.json"
    with lock.open("x") as f:json.dump(dict(card_sha256=digest(card_path),started_utc=datetime.now(timezone.utc).isoformat()),f)
    images,graphs,banks,geometry,morphology=load_image_inputs()
    truth={}
    # All are registered adaptive-development groups; fold-role APIs still
    # isolate every learned image/RNA object before its held-group prediction.
    for s in SECTIONS:
        truth[s]=read_truth(s,geometry[s]["spot_ids"],frozen_card=card_path)
    context=[]
    for s in SECTIONS:
        for q,a in zip(geometry[s]["query_definitions"],geometry[s]["query_rows"]):
            if q["family"]=="fitting_augmentation_single_edge":continue
            measured={}
            for name,w in (("primary_CD3D_TRAC",np.array([.5,.5,0.,0.])),
                           ("intended_CD3D_TRAC_CD3E",np.array([1/3,1/3,1/3,0.])),
                           ("CD8A_subset",np.array([0.,0.,0.,1.]))):
                value=measured_reports(a[None,:],truth[s]["expression"],w)[0]
                measured[name]=float(value) if np.isfinite(value) else None
            context.append(dict(group=s,query=q["query_id"],family=q["family"],measured_contrasts=measured,
                                row_missing_ids=q["missing_truth_spot_ids"],marker_headers=truth[s]["marker_headers"],
                                stored_gene_count=truth[s]["ordered_gene_count"]))
    json_dump(out/"descriptive_truth_context.json",context)
    journal=out/"journal.jsonl"
    results,tuning,noise=[],{},{}
    primary={s:measured_reports(geometry[s]["query_rows"][:1],truth[s]["expression"],np.array([.5,.5,0.,0.]))[0] if geometry[s]["query_definitions"][0]["geometry_available"] else np.nan for s in SECTIONS}
    with threadpool_limits(limits=1),journal.open("a",encoding="utf-8") as log:
        for outer in SECTIONS:
            fit=[s for s in SECTIONS if s!=outer]
            inner_targets=[s for s in fit if np.isfinite(primary[s])]
            scores={f:np.zeros(len(card["configs"][f])) for f in FAMILIES}
            for val in inner_targets:
                pool=make_pool([s for s in fit if s!=val],[val],[outer],images,graphs,banks,truth,morphology)
                for family in FAMILIES:
                    for k,cfg in enumerate(card["configs"][family]):
                        pred=fit_predict(pool,family,cfg,val)[0]
                        scores[family][k]+=(pred-primary[val])**2/len(inner_targets)
                item=dict(outer=outer,validation=val,phase="inner_complete",wall_seconds=time.perf_counter()-start)
                log.write(json.dumps(item)+"\n");log.flush();print(json.dumps(item),flush=True)
                if time.perf_counter()-start>card["wall_ceiling_seconds"] or time.process_time()-cpu>card["cpu_ceiling_seconds"]:raise TimeoutError("prospective resource ceiling")
                del pool
            best={f:int(np.argmin(scores[f])) for f in FAMILIES}
            tuning[outer]={f:dict(selected=best[f],scores=scores[f].tolist(),config=card["configs"][f][best[f]]) for f in FAMILIES}
            tolerance=thinning_repeat_tolerance([(s,geometry[s]["query_rows"][0],truth[s]) for s in fit if np.isfinite(primary[s])])
            noise[outer]=tolerance
            pool=make_pool(fit,[],[outer],images,graphs,banks,truth,morphology)
            # Prediction metadata checkpoint precedes evaluation scoring for
            # this outer role; fitted arrays remain local and no calibration.
            json_dump(out/f"{outer}_fit_roles.json",dict(fit=fit,evaluation=outer,selected=tuning[outer],tolerance=tolerance))
            for family in FAMILIES:
                predictions=fit_predict(pool,family,card["configs"][family][best[family]],outer,save_dir=out/f"{outer}_models")
                actual=measured_reports(geometry[outer]["query_rows"][geometry[outer]["query_truth_available"]],truth[outer]["expression"],np.array([.5,.5,0.,0.]))
                selected=[q for q in geometry[outer]["query_definitions"] if q["truth_available"]]
                if not selected:
                    results.append(dict(group=outer,family=family,query=geometry[outer]["query_ids"][0],query_family="primary_all_boundary",prediction=None,truth=None,actions={"1":"unavailable","2":"unavailable"}))
                for q,pred,true in zip(selected,predictions,actual):
                    if q["family"]=="fitting_augmentation_single_edge":continue
                    if not np.isfinite(pred):raise ValueError("nonfinite model prediction")
                    results.append(dict(group=outer,family=family,query=q["query_id"],query_family=q["family"],prediction=float(pred),truth=float(true) if np.isfinite(true) else None,
                                        squared_error=float((pred-true)**2) if np.isfinite(true) else None,delta=tolerance["delta"],actions={str(m):report_action(pred,true,m*tolerance["delta"]) for m in (1,2)}))
            item=dict(outer=outer,phase="outer_complete",wall_seconds=time.perf_counter()-start)
            log.write(json.dumps(item)+"\n");log.flush();print(json.dumps(item),flush=True);del pool
    json_dump(out/"report_rows.json",results);json_dump(out/"tuning.json",tuning);json_dump(out/"tolerance.json",noise)
    summary=summarize(results,noise)
    summary["fitted_array_hashes"]={p.relative_to(out).as_posix():digest(p) for p in out.glob("*_models/*.npz")}
    summary.update(card_sha256=digest(card_path),cpu_seconds=time.process_time()-cpu,wall_seconds=time.perf_counter()-start,peak_process_bytes=psutil.Process().memory_info().peak_wset,ncal=0,calibration_threshold="Infinity",calibrated_claims=0)
    json_dump(out/"summary.json",summary);print(json.dumps(summary),flush=True)


def summarize(rows,noise):
    primary=[r for r in rows if r["query_family"]=="primary_all_boundary"]
    groups=[s for s in SECTIONS if any(r["group"]==s and r["truth"] is not None for r in primary)]
    losses={f:np.array([next(r["squared_error"] for r in primary if r["group"]==s and r["family"]==f) for s in groups]) for f in FAMILIES}
    rng=np.random.default_rng(20260930);indices=rng.integers(0,len(groups),size=(10000,len(groups)))
    comparisons={};controls=[f for f in FAMILIES if f!="A_REPORT_RELATIONAL"]
    sampling=np.mean([noise[s]["squared_noise_reference"] for s in groups])
    actions={f:{str(m):{a:sum(r["actions"][str(m)]==a for r in primary if r["family"]==f) for a in ("correct","wrong","abstain","unavailable")} for m in (1,2)} for f in FAMILIES}
    for f in controls:
        difference=losses[f]-losses["A_REPORT_RELATIONAL"]
        boot=difference[indices].mean(axis=1);alpha=.05/(2*len(controls))
        comparisons[f]=dict(control_minus_A=float(difference.mean()),paired_group_differences=difference.tolist(),descriptive_simultaneous_interval=np.quantile(boot,[alpha,1-alpha]).tolist(),sampling_noise_reference=float(sampling))
    absorbed=[f for f in controls if losses[f].mean()<=losses["A_REPORT_RELATIONAL"].mean() and all(actions[f][str(m)]["correct"]>=actions["A_REPORT_RELATIONAL"][str(m)]["correct"] and actions[f][str(m)]["wrong"]<=actions["A_REPORT_RELATIONAL"][str(m)]["wrong"] for m in (1,2))]
    advance=all(c["descriptive_simultaneous_interval"][0]>0 and c["control_minus_A"]>sampling for c in comparisons.values()) and all(actions["A_REPORT_RELATIONAL"][str(m)]["correct"]>actions[f][str(m)]["correct"] and actions["A_REPORT_RELATIONAL"][str(m)]["wrong"]<=actions[f][str(m)]["wrong"] for f in controls for m in (1,2))
    return dict(schema="virtualst.m1a_adaptive_summary.v1",decision="STOP_ABSORBED_DESCRIPTIVE" if absorbed else "PRELIMINARY_SIGNAL" if advance else "UNCERTAIN_DESCRIPTIVE",groups=groups,all_registered_groups=list(SECTIONS),patient_equal_mse={f:float(v.mean()) for f,v in losses.items()},per_group_squared_error={f:dict(zip(groups,v.tolist())) for f,v in losses.items()},comparisons=comparisons,operational_actions=actions,absorbing_controls=absorbed,limits="Seven adaptive source individuals, one cohort, supplied H&E annotations, operational split-count tolerance only; no independent confirmation, clinical marker threshold, calibration, new theory or full N3 completion")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--card",required=True)
    run(parser.parse_args().card)
