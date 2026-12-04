"""Part 13b: CLV of 9-book and Fixed plays against Pinnacle's closing number (the Pinnacle log's last_true for the
same game|player|stat|line|side, i.e. Pinnacle's no-vig price, 9-book ladder shifted to match it). Clustered SE."""
import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
import json, math, numpy as np, pandas as pd
P=REPOS+"/prop-ladder/data"
def imp(a):
    a=float(a); return 100/(a+100) if a>0 else -a/(-a+100)
def cl(x,c):
    x=pd.Series(np.asarray(x,float)); m=x.mean(); r=(x-m).groupby(np.asarray(c)).sum(); G=len(r)
    return m, math.sqrt((r**2).sum()*G/(G-1))/len(x), G
pin=pd.DataFrame(json.load(open(f"{P}/pin_plays_log.json")).values())
pin["k5"]=pin.key.str.rsplit("|",n=1).str[0]
pclose=pin.drop_duplicates("k5").set_index("k5").last_true
for f in ["plays_log.json","fixed_plays_log.json"]:
    d=pd.DataFrame(json.load(open(f"{P}/{f}")).values())
    d=d[d.status=="graded"].copy(); d["k5"]=d.key.str.rsplit("|",n=1).str[0]
    d=d.join(pclose.rename("pin_close"),on="k5",how="inner")
    d["fi"]=d.first_odds.apply(imp); c=d.game+"|"+d.pid+"|"+d.stat
    m,se,G=cl(d.pin_close-d.fi,c)
    y=(d.result=="win").astype(float); nb=d.result.isin(["win","loss"])
    roi,rse,_=cl(d.profit/10,c)
    print(f"{f}: plays with a Pinnacle close {len(d)} (props {G}); CLV vs Pinnacle close {m*100:+.2f} +- {se*100:.2f} pts; "
          f"ROI {roi*100:+.1f} +- {rse*100:.1f}; won {y[nb].mean()*100:.1f}% vs Pinnacle close said {d.pin_close[nb].mean()*100:.1f}% vs price {d.fi[nb].mean()*100:.1f}%")
    for s in ["NBA","NFL"]:
        e=d[d.sport==s]
        if len(e):
            m,se,G=cl(e.pin_close-e.fi,e.game+"|"+e.pid+"|"+e.stat); print(f"   {s}: n={len(e)} CLV {m*100:+.2f} +- {se*100:.2f}")
