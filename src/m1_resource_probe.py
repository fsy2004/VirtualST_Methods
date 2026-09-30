"""Actual image/geometry shapes with seeded artificial RNA for resource cost.

This never opens a native count value and never estimates method efficacy.
"""
from __future__ import annotations

import json
import argparse
from pathlib import Path
import time

import numpy as np
import psutil
from threadpoolctl import threadpool_limits

from src.run_m1a_her2st import ROOT, SECTIONS, FAMILIES, configs, load_image_inputs, make_pool, fit_predict, json_dump
from src.m1_her2st_encoder import digest


def main(version="v001"):
    path=ROOT/f"manifests/m1_numerical_resource_pilot_{version}.json"
    card=json.loads(path.read_text())
    start,cpu=time.perf_counter(),time.process_time()
    images,graphs,banks,geometry,morph=load_image_inputs()
    rng=np.random.default_rng(card["seed"])
    truth={s:dict(expression=rng.normal(size=(len(geometry[s]["spot_ids"]),2))) for s in SECTIONS}
    for s in SECTIONS:truth[s]["expression"][~geometry[s]["count_row_present"]]=np.nan
    fit=list(SECTIONS[:6]);val="G2";evaluation="H1"
    results=[]
    with threadpool_limits(limits=1):
        t=time.perf_counter()
        pool=make_pool(fit,[val],[evaluation],images,graphs,banks,truth,morph)
        preparation=time.perf_counter()-t
        for family in FAMILIES:
            ft=time.perf_counter()
            for config in configs()[family]:
                pred=fit_predict(pool,family,config,val)
                if not np.all(np.isfinite(pred)):raise ValueError("synthetic fixture returned nonfinite")
            results.append(dict(family=family,configs=len(configs()[family]),wall_seconds=time.perf_counter()-ft))
            print(json.dumps(results[-1]),flush=True)
            if time.perf_counter()-start>card["wall_ceiling_seconds"]:raise TimeoutError("pilot ceiling")
    receipt=dict(schema="virtualst.m1_numerical_resource_pilot.v1",RNA_read=False,efficacy=False,
                 source="Real frozen H&E/geometry shapes plus independent seeded artificial targets",
                 card_sha256=digest(path),code_sha256=digest(__file__),families=results,prepare_seconds=preparation,
                 cpu_seconds=time.process_time()-cpu,wall_seconds=time.perf_counter()-start,
                 peak_process_bytes=psutil.Process().memory_info().peak_wset,
                 all_configs=sum(x["configs"] for x in results))
    receipt["source_hashes"]={p:digest(ROOT/p) for p in ("src/run_m1a_her2st.py","src/m1_relational_field.py","src/m1_her2st_geometry.py")}
    receipt["ridge_cache"]=__import__("src.m1_relational_field",fromlist=["ridge_cache_info"]).ridge_cache_info()
    json_dump(ROOT/f"experiments/M1_NUMERICAL_RESOURCE_PILOT_{version}.json",receipt)
    print(json.dumps(receipt),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--version",choices=("v001","v002"),default="v001")
    main(parser.parse_args().version)
