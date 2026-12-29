"""Same SLDvec adapter and selection seed on the separately screened DigiLeTs participants."""
import csv
import io
import sys
from types import FunctionType
import numpy as np

from audit.geometry import OUT
from stress.external import extra_jobs
from stress.evaluate import verify, RESULTS, CONDITIONS
from stress import sld_transfer, sld_stats


def sample():
    verify()
    groups = {}
    for w,j,strokes,_ in extra_jobs():
        groups.setdefault(w,{})[j] = strokes
    assert len(groups)==21
    picks = {}
    for w,group in sorted(groups.items()):
        j = int(np.random.default_rng([987123,w]).choice(sorted(group)))
        picks[w,j] = group[j]
    return picks


def analyze(check):
    keys = sld_transfer.keys(sample())
    refs = sld_transfer.read_rows(OUT/"sld.csv",keys)
    assert set(refs)==keys
    pairs = {c:{} for c in CONDITIONS}
    with (RESULTS/"additional.csv").open() as f:
        for row in csv.DictReader(f):
            w,j,c = int(row["writer"]),int(row["index"]),row["condition"]
            if (w,j,c) in refs:
                s = refs.pop((w,j,c))
                pairs[c][w] = (float(row["proposed"]),float(s["sld"]),
                               s["sld_status"]=="ok",int(s["sld_calls"]))
    assert not refs
    draws = np.random.default_rng(671419).integers(21,size=(4000,21))
    rows = [sld_stats.summary(c,v,draws) for c,v in pairs.items()]
    out = io.StringIO()
    fp = csv.DictWriter(out,fieldnames=rows[0],lineterminator="\n")
    fp.writeheader()
    fp.writerows(rows)
    for file,content in [(OUT/"sld_summary.csv",out.getvalue())]:
        if check:
            assert file.read_text()==content
        else:
            file.write_text(content)


if __name__=="__main__":
    check = "--check" in sys.argv
    if "--replay" in sys.argv:
        from stress import replay
        replay_sld = FunctionType(replay.sld_replay.__code__,dict(vars(replay),RESULTS=OUT))
        sld_transfer.sample = sample
        replay_sld()
        check = True
    if not check:
        run = FunctionType(sld_transfer.run.__code__,dict(vars(sld_transfer),sample=sample,RESULTS=OUT))
        run()
    analyze(check)
