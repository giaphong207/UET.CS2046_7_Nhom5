"""Supplementary read-only arithmetic check of the saved A5 exploratory artifacts.
Not a D QA sign-off, not a model rerun, not an authorization.
Requires NumPy. Run with --help for arguments.
"""
import argparse, csv, hashlib, json, platform
from pathlib import Path
import numpy as np

EXPECTED = {
    "bootstrap_draws.npz": "d8f7e86e3be5845eb0ea19ab7ddcbd51f9ad84e2a809c655aa2e6ad1a3976879",
    "predictions.npz": "ac2bd385c4661c8ec191cbc1cac8c1a49a95072e939289005319f921bcfcf239",
    "bootstrap.csv": "04501ca6f9888dbd3bd39833ab051f69e08ee6cf8af87d32513243baf75e7e9b",
    "run_manifest.json": "7f91e579c19911e19fc3370320159dc3a286bca0ccf8d0cd9223217ac59b2f72",
}
PAIRS = [
    ("AP","B2_minus_B1","B2","B1"),
    ("AP","B3_minus_B1","B3","B1"),
    ("AP","A1_minus_B3","A1","B3"),
    ("AP","REDUCED_minus_A2","REDUCED","A2"),
    ("AP","FINAL_minus_B3","FINAL","B3"),
    ("F2","F2_A1_minus_B3_at_reference_threshold","A1","B3"),
    ("F2","F2_A2_minus_A1","A2","A1"),
    ("F2","F2_REDUCED_minus_A2","REDUCED","A2"),
]
def check(ok, message):
    if not ok:
        raise ValueError(message)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a5-dir",type=Path,required=True)
    parser.add_argument("--split",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    d=args.a5_dir
    for n,h in EXPECTED.items():
        actual=hashlib.sha256((d/n).read_bytes()).hexdigest()
        check(actual==h, f"Hash mismatch: {n}")
        print(f"SHA256 {n}: {actual} PASS")
    with np.load(d/"predictions.npz",allow_pickle=False) as p:
        y=p["y_true"].astype(np.int64)
        check(np.isin(p["y_true"], [0,1]).all(), "Invalid labels")
        ids=p["row_index"]
        scores={k:p[k].astype(np.float64) for k in p.files if k not in {"y_true","row_index"}}
    with np.load(d/"bootstrap_draws.npz",allow_pickle=False) as b:
        dids=b["row_index"]
        draws=b["indices"]
        valid=b["valid"]
    with np.load(args.split,allow_pickle=False) as s:
        test=s["test"]
        check(not np.intersect1d(ids,s["train"]).size and not np.intersect1d(ids,s["validation"]).size,"Split overlap")
    n=len(y)
    check(n==38052 and len(np.unique(ids))==n and np.array_equal(ids,dids) and np.array_equal(ids,test),"Row order mismatch")
    check(int(y.sum())==5302,"Unexpected label count")
    check(draws.shape==(1000,n) and valid.shape==(1000,) and valid.dtype==bool and np.issubdtype(draws.dtype,np.integer),"Draw shape/type")
    check(draws.min()>=0 and draws.max()<n,"Draw out of bounds")
    rng=np.random.default_rng(42)
    valid_calc=np.empty(len(draws),dtype=bool)
    for i,idx in enumerate(draws):
        check(np.array_equal(idx,rng.integers(0,n,size=n,dtype=np.int64)),f"Seed mismatch at {i}")
        labels=y[idx]
        valid_calc[i]=labels.min()!=labels.max()
    check(np.array_equal(valid,valid_calc) and valid.sum()==1000,"Valid mask mismatch")
    check(all(v.shape==y.shape and np.isfinite(v).all() and ((v>=0)&(v<=1)).all() for v in scores.values()),"Invalid scores")
    manifest=json.loads((d/"run_manifest.json").read_text())
    check(manifest["scope"]=="EXPLORATORY_NOT_INDEPENDENTLY_APPROVED","Scope mismatch")
    for a,b in [("FINAL","B3"),("REDUCED","A3-10"),("A2","A1")]:
        check(np.array_equal(scores[a],scores[b]),f"Alias mismatch {a}/{b}")
    print(f"Rows={n}; positives={y.sum()}; test/draw/prediction row order PASS; train/validation disjoint")
    print("1000 attempts, 1000 valid, 0 excluded; all draws match seed 42; aliases PASS")
    print("Labels are stored labels; raw CSV not revalidated in this check.")
    rows=list(csv.DictReader((d/"bootstrap.csv").open(encoding="utf-8",newline="")))
    check([(r["metric"],r["comparison"],r["arm_a"],r["arm_b"]) for r in rows]==PAIRS,"Unexpected contrasts")
    # AP is computed by score-tie group, treating a repeated bootstrap row
    # as an integer multiplicity. This equals non-interpolated AP.
    aps={}
    for arm in sorted({a for mt,_,a,b in PAIRS if mt=="AP"}|{b for mt,_,a,b in PAIRS if mt=="AP"}):
        values=scores[arm]
        _,inv=np.unique(values,return_inverse=True)
        group=inv.max()-inv
        size=int(group.max())+1
        def ap(weights, group=group, size=size):
            counts=np.bincount(group,weights=weights,minlength=size)
            pos=np.bincount(group,weights=weights*y,minlength=size)
            total=np.cumsum(counts); cum_pos=np.cumsum(pos)
            precision=np.divide(cum_pos,total,out=np.zeros_like(total),where=total>0)
            return float(np.sum(precision*pos)/pos.sum())
        aps[arm]=ap
    f2s={}
    thresholds=manifest["thresholds"]
    for r in rows:
        if r["metric"]!="F2":
            continue
        for suffix in ["a","b"]:
            arm=r["arm_"+suffix]
            t=.5 if r["comparison"]==PAIRS[5][1] else float(thresholds[arm])
            check(abs(t-float(r["threshold_"+suffix]))<=1e-15,"Threshold mismatch")
            key=(arm,t)
            if key in f2s: continue
            pred=scores[arm]>=t
            tp_mask=(y==1)&pred
            fp_mask=(y==0)&pred
            fn_mask=(y==1)&~pred
            def f2(w,tp_mask=tp_mask,fp_mask=fp_mask,fn_mask=fn_mask):
                tp=w[tp_mask].sum(); fp=w[fp_mask].sum(); fn=w[fn_mask].sum()
                den=5*tp+4*fn+fp
                return float(5*tp/den) if den else 0.0
            f2s[key]=f2
    functions=[]
    for r in rows:
        a,b=r["arm_a"],r["arm_b"]
        if r["metric"]=="AP": functions.append((aps[a],aps[b]))
        else:
            ta,tb=(.5,.5) if r["comparison"]==PAIRS[5][1] else (thresholds[a],thresholds[b])
            functions.append((f2s[(a,ta)],f2s[(b,tb)]))
    # Cache each arm/statistic per draw, not one redundant sort per contrast.
    funcs=list(dict.fromkeys(f for pair in functions for f in pair))
    lookup={f:i for i,f in enumerate(funcs)}
    def evaluate(w):
        vals=[f(w) for f in funcs]
        return [vals[lookup[a]]-vals[lookup[b]] for a,b in functions]
    points=evaluate(np.ones(n,dtype=np.int64))
    boot=np.array([evaluate(np.bincount(idx,minlength=n)) for idx in draws[valid]])
    lows,highs=np.percentile(boot,[2.5,97.5],axis=0,method="linear")
    result=[]
    for i,r in enumerate(rows):
        err=max(abs(points[i]-float(r["point"])),abs(lows[i]-float(r["ci_low"])),abs(highs[i]-float(r["ci_high"])))
        check((int(r["attempted"]),int(r["valid"]),int(r["excluded"]))==(1000,1000,0),"CSV draw count mismatch")
        result.append(dict(metric=r["metric"],comparison=r["comparison"],point_original=r["point"],point_recomputed=points[i],ci_low_original=r["ci_low"],ci_low_recomputed=lows[i],ci_high_original=r["ci_high"],ci_high_recomputed=highs[i],max_abs_error=err,status="PASS" if err<=1e-5 else "FAIL"))
        print(f'{r["metric"]:2} {r["comparison"]:42} {points[i]: .10f} [{lows[i]: .10f}, {highs[i]: .10f}] err={err:.3e} {result[-1]["status"]}')
    with args.output.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=result[0]); writer.writeheader(); writer.writerows(result)
    print("Python",platform.python_version(),"NumPy",np.__version__)
    print(f'{sum(r["status"]=="PASS" for r in result)}/8 at absolute tolerance 1e-5; not D acceptance; no model fitting/inference.')
    return 0 if all(r["status"]=="PASS" for r in result) else 1

if __name__=="__main__":
    raise SystemExit(main())
