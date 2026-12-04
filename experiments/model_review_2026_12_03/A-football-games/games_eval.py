"""Game model vs market on every archived 2026 game (live builds only, not walk-forward backfill).
Archive = the board as it stood at the last refresh before kickoff (docs/archive, docs/cfb/archive).
For each league: margin/total error of raw model, blended projection and the market line;
Brier/log loss of the board's probabilities vs the market's no-vig and the closing no-vig (results.close_prob)
for home spread, over, home moneyline. Paired differences with SE."""
import os as _os  # review paths: set REVIEW_REPOS (folder holding the repo clones) and REVIEW_WORK (scratch folder)
REPOS = _os.environ.get("REVIEW_REPOS", _os.path.expanduser("~/rhyman7"))
WORK = _os.environ.get("REVIEW_WORK", _os.path.expanduser("~/review/work"))
PFF = _os.environ.get("REVIEW_PFF", _os.path.expanduser("~/pff-data"))
import json, glob, numpy as np, pandas as pd, os
B=REPOS+'/fb-value-board/docs/'
def load(path):
    ix=json.load(open(path+'/index.json'))
    rows=[]
    for w in ix['weeks']:
        if w.get('backfilled'): continue
        d=json.load(open(path+'/'+w['file']))
        for gid,g in d['games'].items():
            r=d['results'].get(gid)
            if not r or r.get('home_score') is None: continue
            hm=r['home_score']-r['away_score']; tot=r['home_score']+r['away_score']
            row=dict(week=d['week'],gid=gid,early=g.get('early'),weight=g.get('weight'),anchor=g.get('anchor'),
                     mkt_s=g['market']['spread'],mkt_t=g['market']['total'],mod_m=g['model']['margin'],mod_t=g['model']['total'],
                     pr_m=g['proj']['margin'],pr_t=g['proj']['total'],hm=hm,tot=tot,
                     w_adj=g['win']['adj'],w_raw=g['win']['raw'],w_mkt=g['win']['market'])
            res={(b['market'],b['side']):b for b in r.get('bets',[])}
            bets={(b['market'],b['side']):b for b in g.get('bets',[])}
            for (mk,sd) in [('Spread','home'),('Total','over'),('Moneyline','home')]:
                b=bets.get((mk,sd)); rr=res.get((mk,sd))
                if b and rr and rr.get('result') in ('W','L'):
                    row[mk+'_p']=b['prob']; row[mk+'_raw']=b['raw_prob']; row[mk+'_mkt']=b['market_prob']
                    row[mk+'_close']=rr.get('close_prob'); row[mk+'_y']=1.0 if rr['result']=='W' else 0.0
            rows.append(row)
    return pd.DataFrame(rows)
def paired(a,b):
    d=np.asarray(a)-np.asarray(b); d=d[~np.isnan(d)]
    return d.mean(), d.std(ddof=1)/np.sqrt(len(d)), len(d)
out=[]
for lg,p in [('NFL',B+'archive'),('CFB',B+'cfb/archive')]:
    df=load(p)
    print(f'===== {lg}: {len(df)} graded games, weeks {sorted(df.week.unique())}')
    for sub,name in [(df,'all'),(df[df.early!=True],'current-line'),(df[df.early==True],'early')]:
        if len(sub)<5: continue
        ae=lambda x,y:np.abs(x-y)
        m_mkt=ae(sub.mkt_s,sub.hm); m_pr=ae(sub.pr_m,sub.hm); m_mod=ae(sub.mod_m,sub.hm)
        print(f' [{name}] n={len(sub)} margin MAE  market {m_mkt.mean():.2f}  proj {m_pr.mean():.2f}  model {m_mod.mean():.2f}')
        print('   proj-market MAE diff %.3f se %.3f n %d'%paired(m_pr,m_mkt), ' model-market %.3f se %.3f n %d'%paired(m_mod,m_mkt))
        se_=lambda x,y:(x-y)**2
        print('   RMSE market %.2f proj %.2f model %.2f'%(np.sqrt(se_(sub.mkt_s,sub.hm).mean()),np.sqrt(se_(sub.pr_m,sub.hm).mean()),np.sqrt(se_(sub.mod_m,sub.hm).mean())))
        t_mkt=ae(sub.mkt_t,sub.tot); t_pr=ae(sub.pr_t,sub.tot); t_mod=ae(sub.mod_t,sub.tot)
        print(f'   total MAE market {t_mkt.mean():.2f} proj {t_pr.mean():.2f} model {t_mod.mean():.2f}; proj-mkt %.3f se %.3f; model-mkt %.3f se %.3f'%(paired(t_pr,t_mkt)[:2]+paired(t_mod,t_mkt)[:2]))
        for mk in ['Spread','Total','Moneyline']:
            s=sub.dropna(subset=[mk+'_p',mk+'_y',mk+'_mkt'])
            if len(s)<5: continue
            y=s[mk+'_y']
            br=lambda p:(p-y)**2
            ll=lambda p:-(y*np.log(np.clip(p,1e-4,1-1e-4))+(1-y)*np.log(np.clip(1-p,1e-4,1-1e-4)))
            line=f'   {mk:9s} n={len(s)} Brier board {br(s[mk+"_p"]).mean():.4f} raw {br(s[mk+"_raw"]).mean():.4f} mkt {br(s[mk+"_mkt"]).mean():.4f}'
            c=s.dropna(subset=[mk+'_close'])
            line+=f' close {((c[mk+"_close"]-c[mk+"_y"])**2).mean():.4f}(n{len(c)})'
            print(line)
            print('      board-mkt Brier %.4f se %.4f | raw-mkt %.4f se %.4f | board-close %.4f se %.4f | logloss board-mkt %.4f se %.4f'%(
                paired(br(s[mk+'_p']),br(s[mk+'_mkt']))[:2]+paired(br(s[mk+'_raw']),br(s[mk+'_mkt']))[:2]+
                paired((c[mk+'_p']-c[mk+'_y'])**2,(c[mk+'_close']-c[mk+'_y'])**2)[:2]+paired(ll(s[mk+'_p']),ll(s[mk+'_mkt']))[:2]))
    # straight-up winner win prob
    s=df.dropna(subset=['w_adj','w_mkt']); s=s[s.hm!=0]; y=(s.hm>0).astype(float)
    print('  win prob (home) n=%d Brier adj %.4f raw %.4f mkt %.4f; adj-mkt %.4f se %.4f'%((len(s),((s.w_adj-y)**2).mean(),((s.w_raw-y)**2).mean(),((s.w_mkt-y)**2).mean())+paired((s.w_adj-y)**2,(s.w_mkt-y)**2)[:2]))
    df.to_csv(fWORK+'/A-football-games/{lg}_archive_games.csv',index=False)
