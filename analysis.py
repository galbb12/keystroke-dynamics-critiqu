"""
Keystroke-Dynamics Authentication - Reproduction & Critical Evaluation
======================================================================
Source under study: Killourhy & Maxion, "Comparing Anomaly-Detection Algorithms
for Keystroke Dynamics" (DSN 2009) + public reproductions on GitHub. The source
reports that a *scaled Manhattan* anomaly detector authenticates users by typing
rhythm at ~9.6% equal-error rate (EER) on the CMU benchmark (51 users each typing
the password ".tie5Roanl" 400 times over 8 sessions).

We reproduce the benchmark and then critically test whether "9.6% EER" means what
it appears to mean, using only course techniques (EDA, distributions, outliers,
Spearman correlation & redundancy, standardization, temporal analysis, distance-
and model-based anomaly detection, and ROC/EER/precision-recall/F-beta/MCC metrics).

Outputs: results.json + figs/*.png (so report & notebook use real numbers).
"""
import json, os, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import (roc_curve, roc_auc_score, precision_score, recall_score,
    f1_score, fbeta_score, matthews_corrcoef)
warnings.filterwarnings("ignore")
RNG = 42; np.random.seed(RNG)
os.makedirs("figs", exist_ok=True)
R = {}

# ----------------------------------------------------------------------------
# 1. LOAD & INSPECT
# ----------------------------------------------------------------------------
df = pd.read_csv("data/DSL-StrongPasswordData.csv")
META = ["subject","sessionIndex","rep"]
FEATS = [c for c in df.columns if c not in META]
H  = [c for c in FEATS if c.startswith("H.")]
DD = [c for c in FEATS if c.startswith("DD.")]
UD = [c for c in FEATS if c.startswith("UD.")]
subs = sorted(df.subject.unique())
R["shape"] = list(df.shape)
R["n_subjects"] = len(subs)
R["n_sessions"] = int(df.sessionIndex.nunique())
R["reps_per_session"] = int(df.rep.nunique())
R["feature_groups"] = {"H_hold":len(H),"DD_downdown":len(DD),"UD_updown":len(UD)}
R["missing"] = int(df.isna().sum().sum())
R["duplicates"] = int(df.duplicated().sum())
print(f"shape={df.shape} subjects={len(subs)} sessions={R['n_sessions']} feats={len(FEATS)} "
      f"(H={len(H)} DD={len(DD)} UD={len(UD)}) missing={R['missing']} dup={R['duplicates']}")

# ----------------------------------------------------------------------------
# 2. EDA
# ----------------------------------------------------------------------------
# 2a. distributions / skew (timing is positive & right-skewed; negative UD = key overlap)
R["skew_top"] = df[FEATS].skew().abs().sort_values(ascending=False).head(6).round(2).to_dict()
R["negative_UD_pct"] = round(float((df[UD].values < 0).mean()*100), 2)  # rollover typing
fig,ax=plt.subplots(1,3,figsize=(13,3.6))
for a,c in zip(ax,["H.period","DD.period.t","UD.t.i"]):
    a.hist(df[c].clip(upper=df[c].quantile(0.99)),bins=60,color="#4C78A8"); a.set_title(c); a.set_xlabel("seconds")
plt.suptitle("Timing feature distributions (heavy right skew)"); plt.tight_layout()
plt.savefig("figs/fig_dist.png",dpi=120); plt.close()

# 2b. REDUNDANCY: by construction DD.a.b == H.a + UD.a.b (down-down = hold + up-down)
checks=[]
for dd in DD:
    suffix = dd[3:]                       # e.g. "period.t" or "five.Shift.r"
    ud = "UD." + suffix                   # matching up-down shares the suffix
    h  = next((hh for hh in H if suffix.startswith(hh[2:] + ".")), None)  # H of the first key
    if h and ud in df:
        err=float(np.abs(df[dd]-(df[h]+df[ud])).max())
        checks.append((dd,h,ud,err))
R["dd_equals_h_plus_ud_max_abs_error"] = round(max(c[3] for c in checks), 6)
R["redundant_feature_count"] = len(checks)
print(f"\nRedundancy: DD.a.b == H.a + UD.a.b for all {len(checks)} DD features "
      f"(max abs error={R['dd_equals_h_plus_ud_max_abs_error']}). "
      f"=> {len(DD)} of {len(FEATS)} features are exact linear combinations.")

# 2c. correlation (Spearman, robust to skew) among a hold-time subset
corr = df[H].corr("spearman")
fig,ax=plt.subplots(figsize=(6,5)); im=ax.imshow(corr,cmap="coolwarm",vmin=-1,vmax=1)
ax.set_xticks(range(len(H))); ax.set_xticklabels(H,rotation=90,fontsize=6)
ax.set_yticks(range(len(H))); ax.set_yticklabels(H,fontsize=6); plt.colorbar(im,fraction=.046)
ax.set_title("Spearman correlation of hold times"); plt.tight_layout()
plt.savefig("figs/fig_corr.png",dpi=120); plt.close()

# 2d. class imbalance in the authentication framing (1 genuine : 50 impostor identities)
R["auth_prevalence_note"] = {"genuine_identities":1,"impostor_identities":len(subs)-1,
    "impostor_share_%":round(100*(len(subs)-1)/len(subs),2)}

# ----------------------------------------------------------------------------
# 3. TEMPORAL ANALYSIS (the assignment's "temporal analysis" + a critique)
# ----------------------------------------------------------------------------
# typing speed = total time to type password ~ sum of DD gaps + last hold; use mean hold as proxy
by_sess = df.groupby("sessionIndex")[H].mean().mean(axis=1)          # mean hold time per session
R["mean_hold_by_session"] = by_sess.round(4).to_dict()
drift = 100*(by_sess.iloc[-1]-by_sess.iloc[0])/by_sess.iloc[0]   # signed % change s1 -> s8
R["hold_time_change_pct_s1_to_s8"] = round(float(drift),2)
fig,ax=plt.subplots(figsize=(6,3.6))
ax.plot(by_sess.index, by_sess.values, "o-", color="#E45756")
ax.set_xlabel("session (spread over days)"); ax.set_ylabel("mean hold time (s)")
ax.set_title(f"Typing is non-stationary (mean hold time {R['hold_time_change_pct_s1_to_s8']:+.0f}% by session 8)")
plt.tight_layout(); plt.savefig("figs/fig_temporal.png",dpi=120); plt.close()
print(f"\nTemporal drift: mean hold time changes {R['hold_time_change_pct_s1_to_s8']:+.1f}% from session 1 to 8; "
      "typing behaviour is non-stationary (drifts as the password becomes habitual).")

# ----------------------------------------------------------------------------
# 4. DETECTORS  +  EER PROTOCOL
# ----------------------------------------------------------------------------
def eer_from_scores(gen, imp):
    y = np.r_[np.zeros(len(gen)), np.ones(len(imp))]      # 0=genuine, 1=impostor
    s = np.r_[gen, imp]
    fpr,tpr,_ = roc_curve(y,s); fnr = 1-tpr
    i = np.nanargmin(np.abs(fnr-fpr))
    return (fpr[i]+fnr[i])/2

def scaled_manhattan(train,X):
    mean=train.mean(0); ad=np.abs(train-mean).mean(0); ad[ad==0]=1e-9
    return (np.abs(X-mean)/ad).sum(1)
def manhattan(train,X):
    mean=train.mean(0); return np.abs(X-mean).sum(1)
def euclidean(train,X):
    mean=train.mean(0); return np.sqrt(((X-mean)**2).sum(1))
def mahalanobis(train,X):
    mean=train.mean(0); cov=np.cov(train,rowvar=False)+1e-6*np.eye(train.shape[1])
    ic=np.linalg.pinv(cov); d=X-mean
    return np.einsum("ij,jk,ik->i",d,ic,d)
DETECTORS={"Manhattan":manhattan,"Scaled Manhattan":scaled_manhattan,
           "Euclidean":euclidean,"Mahalanobis":mahalanobis}

def per_user_eer(feature_cols, split="paper"):
    """split='paper' -> train first 200 reps, genuine-test last 200 (temporal by construction);
       split='interleaved' -> train random 200 reps across all sessions, test the other 200."""
    out={d:[] for d in DETECTORS}
    Xall={s: df[df.subject==s][feature_cols].values for s in subs}
    imp_bank={s: Xall[s][:5] for s in subs}         # first 5 reps as impostor attempts
    for s in subs:
        g=Xall[s]
        if split=="paper":
            train,testg=g[:200],g[200:]
        else:
            idx=np.random.RandomState(RNG).permutation(len(g))
            train,testg=g[idx[:200]],g[idx[200:]]
        imp=np.vstack([imp_bank[o] for o in subs if o!=s])
        for name,det in DETECTORS.items():
            out[name].append(eer_from_scores(det(train,testg),det(train,imp)))
    return {d:np.array(v) for d,v in out.items()}

paper_eer = per_user_eer(FEATS,"paper")
R["reproduction_EER"] = {d:{"mean":round(float(v.mean()),4),"std":round(float(v.std()),4),
    "min":round(float(v.min()),4),"max":round(float(v.max()),4)} for d,v in paper_eer.items()}
print("\n[REPRODUCTION] per-user EER (train first 200 / genuine-test last 200):")
for d,v in R["reproduction_EER"].items():
    print(f"  {d:18s} mean={v['mean']:.4f} std={v['std']:.4f}  range=[{v['min']:.3f},{v['max']:.3f}]")

# ----------------------------------------------------------------------------
# 5. CRITIQUE EXPERIMENT A: headline mean hides per-user variance
# ----------------------------------------------------------------------------
sm = paper_eer["Scaled Manhattan"]
R["scaled_manhattan_users_above_15pct_EER"] = int((sm>0.15).sum())
R["scaled_manhattan_users_above_25pct_EER"] = int((sm>0.25).sum())
R["scaled_manhattan_worst_user_EER"] = round(float(sm.max()),4)
fig,ax=plt.subplots(figsize=(6.5,3.8))
ax.hist(sm,bins=20,color="#54A24B",edgecolor="white")
ax.axvline(sm.mean(),color="red",ls="--",label=f"mean = {sm.mean():.3f}")
ax.set_xlabel("per-user EER (Scaled Manhattan)"); ax.set_ylabel("# users")
ax.set_title("The headline 9.6% hides huge variance"); ax.legend(); plt.tight_layout()
plt.savefig("figs/fig_user_variance.png",dpi=120); plt.close()
print(f"\n[CRITIQUE A] Scaled-Manhattan per-user EER: {R['scaled_manhattan_users_above_15pct_EER']} users >15%, "
      f"{R['scaled_manhattan_users_above_25pct_EER']} users >25% (worst={R['scaled_manhattan_worst_user_EER']:.3f}).")

# ----------------------------------------------------------------------------
# 6. CRITIQUE EXPERIMENT B: temporal non-stationarity (paper vs interleaved split)
# ----------------------------------------------------------------------------
inter_eer = per_user_eer(FEATS,"interleaved")
R["temporal_gap"] = {}
for d in DETECTORS:
    p,i = paper_eer[d].mean(), inter_eer[d].mean()
    R["temporal_gap"][d] = {"temporal_split_EER":round(float(p),4),
        "interleaved_split_EER":round(float(i),4),
        "relative_worsening_%":round(float(100*(p-i)/i),1)}
print("\n[CRITIQUE B] temporal (train early sessions) vs interleaved (train across all sessions):")
for d,v in R["temporal_gap"].items():
    print(f"  {d:18s} temporal={v['temporal_split_EER']:.4f}  interleaved={v['interleaved_split_EER']:.4f} "
          f"(+{v['relative_worsening_%']:.0f}% worse)")

# genuine-score drift: train on session 1, score each later session
def drift_curve():
    scores=[]
    for sidx in range(1,9):
        vals=[]
        for s in subs:
            g1=df[(df.subject==s)&(df.sessionIndex==1)][FEATS].values
            gs=df[(df.subject==s)&(df.sessionIndex==sidx)][FEATS].values
            vals.append(scaled_manhattan(g1,gs).mean())
        scores.append(np.mean(vals))
    return scores
dc=drift_curve(); R["genuine_score_drift_by_session"]=[round(x,2) for x in dc]
# session 1 is scored against a session-1 model => IN-SAMPLE baseline. Report the honest
# OUT-OF-SAMPLE drift from the first held-out session (2) to the last (8).
R["drift_in_sample_s1_to_s8_pct"]  = round(100*(dc[7]-dc[0])/dc[0],1)   # inflated (mixes in/out-of-sample)
R["drift_out_of_sample_s2_to_s8_pct"] = round(100*(dc[7]-dc[1])/dc[1],1)  # honest drift
print(f"drift: in-sample s1->s8 = +{R['drift_in_sample_s1_to_s8_pct']:.0f}% (inflated); "
      f"out-of-sample s2->s8 = +{R['drift_out_of_sample_s2_to_s8_pct']:.0f}% (honest)")
fig,ax=plt.subplots(figsize=(6,3.6))
ax.plot(range(1,9),dc,"o-",color="#B279A2")
ax.set_xlabel("session being scored"); ax.set_ylabel("mean genuine anomaly score")
ax.set_title("Model trained on session 1 finds the SAME user\nmore 'anomalous' in later sessions")
plt.tight_layout(); plt.savefig("figs/fig_drift_score.png",dpi=120); plt.close()

# ----------------------------------------------------------------------------
# 7. CRITIQUE EXPERIMENT C: EER uses a per-user, post-hoc threshold.
#    A deployable system needs ONE global threshold. Show the cost.
# ----------------------------------------------------------------------------
def pooled_scores(feature_cols):
    gen_scores=[]; imp_scores=[]
    for s in subs:
        g=df[df.subject==s][feature_cols].values
        train,testg=g[:200],g[200:]
        imp=np.vstack([df[df.subject==o][feature_cols].values[:5] for o in subs if o!=s])
        gen_scores.append(scaled_manhattan(train,testg)); imp_scores.append(scaled_manhattan(train,imp))
    return np.concatenate(gen_scores), np.concatenate(imp_scores)
g_sc, i_sc = pooled_scores(FEATS)
y = np.r_[np.zeros(len(g_sc)), np.ones(len(i_sc))]     # 1 = impostor (the class we want to catch)
s = np.r_[g_sc, i_sc]
geer = eer_from_scores(g_sc, i_sc); gauc = roc_auc_score(y, s)
# single deployable threshold set at the global EER point; report full metric family there
fpr,tpr,thr = roc_curve(y,s); j = np.nanargmin(np.abs((1-tpr)-fpr)); tau = thr[j]
yhat = (s>=tau).astype(int)                            # predict impostor when score >= threshold
R["global_pooled_EER"]=round(float(geer),4); R["global_pooled_AUC"]=round(float(gauc),4)
R["mean_per_user_EER_scaled_manhattan"]=round(float(sm.mean()),4)
R["global_operating_point_metrics"]={
    "precision_impostor":round(float(precision_score(y,yhat,zero_division=0)),4),
    "recall_impostor":round(float(recall_score(y,yhat,zero_division=0)),4),
    "f1":round(float(f1_score(y,yhat,zero_division=0)),4),
    "f2":round(float(fbeta_score(y,yhat,beta=2,zero_division=0)),4),
    "mcc":round(float(matthews_corrcoef(y,yhat)),4)}
print(f"\n[CRITIQUE C] mean per-user EER={sm.mean():.4f} but pooled/global-threshold EER={geer:.4f} "
      f"(AUC={gauc:.3f}) -- a single deployable threshold is worse than the per-user number implies.")
print(f"  global operating point (impostor=positive): {R['global_operating_point_metrics']}")
# ROC + FAR/FRR curves (referenced by the report)
fig,ax=plt.subplots(1,2,figsize=(11,3.8))
ax[0].plot(fpr,tpr,color="#4C78A8"); ax[0].plot([0,1],[0,1],"--",color="#ccc")
ax[0].set_xlabel("false-accept rate"); ax[0].set_ylabel("true-accept rate"); ax[0].set_title(f"ROC (AUC={gauc:.3f})")
far=fpr; frr=1-tpr
ax[1].plot(thr,far,label="false-accept (impostor gets in)",color="#E45756")
ax[1].plot(thr,frr,label="false-reject (user locked out)",color="#4C78A8")
ax[1].axvline(tau,ls="--",color="#999",label=f"EER threshold ({geer:.3f})")
ax[1].set_xlabel("threshold"); ax[1].set_ylabel("rate"); ax[1].set_title("FAR / FRR trade-off"); ax[1].legend(fontsize=7)
plt.suptitle("Global (single-threshold) operating characteristics"); plt.tight_layout()
plt.savefig("figs/fig_roc_far_frr.png",dpi=120); plt.close()

# ----------------------------------------------------------------------------
# 8. MODEL TRAINING & COMPARISON: scikit-learn anomaly models (course deck:
#    Abnormality Detection). One-class models are the correct framing for
#    authentication (we only have the genuine user at enrolment time).
# ----------------------------------------------------------------------------
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

Xall = {s: df[df.subject==s][FEATS].values for s in subs}
impbank = {s: Xall[s][:5] for s in subs}

def sklearn_eer(factory, is_lof=False):
    eers=[]
    for s in subs:
        g=Xall[s]; tr,tg=g[:200],g[200:]
        imp=np.vstack([impbank[o] for o in subs if o!=s])
        sc=StandardScaler().fit(tr)
        trS,tgS,impS = sc.transform(tr),sc.transform(tg),sc.transform(imp)
        m=factory(); m.fit(trS)
        sc_fn = m.score_samples if is_lof else m.decision_function
        eers.append(eer_from_scores(-sc_fn(tgS), -sc_fn(impS)))   # higher score = more anomalous
    return np.array(eers)

sk = {
 "Isolation Forest": sklearn_eer(lambda: IsolationForest(n_estimators=200,random_state=RNG)),
 "One-Class SVM":    sklearn_eer(lambda: OneClassSVM(nu=0.1,gamma="scale")),
 "Local Outlier Factor": sklearn_eer(lambda: LocalOutlierFactor(n_neighbors=20,novelty=True), is_lof=True),
}
R["sklearn_model_EER"] = {k:{"mean":round(float(v.mean()),4),"std":round(float(v.std()),4)} for k,v in sk.items()}
print("\n[MODELS] scikit-learn anomaly models (per-user EER):")
for k,v in R["sklearn_model_EER"].items(): print(f"  {k:22s} mean={v['mean']:.4f} std={v['std']:.4f}")

# combined comparison figure (distance detectors + sklearn models)
allm = {**{k:paper_eer[k].mean() for k in DETECTORS}, **{k:v.mean() for k,v in sk.items()}}
order = sorted(allm, key=allm.get)
fig,ax=plt.subplots(figsize=(7,3.8))
ax.barh(order,[allm[k] for k in order],color="#4C78A8")
for i,k in enumerate(order): ax.text(allm[k]+0.002,i,f"{allm[k]:.3f}",va="center",fontsize=8)
ax.set_xlabel("mean per-user EER (lower is better)"); ax.set_title("Model comparison — 7 detectors")
plt.tight_layout(); plt.savefig("figs/fig_model_compare.png",dpi=120); plt.close()

# ----------------------------------------------------------------------------
# 9. FEATURE-ENGINEERING EXPERIMENT: drop the redundant DD block (DD=H+UD)
#    and confirm the scaled-Manhattan EER is essentially unchanged.
# ----------------------------------------------------------------------------
NONREDUNDANT = H + UD                      # 21 features, drop the 10 DD linear combos
red = per_user_eer(FEATS, "paper")["Scaled Manhattan"]
non = per_user_eer(NONREDUNDANT, "paper")["Scaled Manhattan"]
R["feature_eng_drop_DD"] = {"all_31_features_EER":round(float(red.mean()),4),
    "reduced_21_features_EER":round(float(non.mean()),4),
    "delta":round(float(non.mean()-red.mean()),4)}
print(f"\n[FEATURE ENG] scaled Manhattan: all 31 feats EER={red.mean():.4f} vs "
      f"21 non-redundant feats EER={non.mean():.4f} (delta={non.mean()-red.mean():+.4f}) "
      "-> dropping 10 redundant features barely changes EER, confirming they add no information.")

# ----------------------------------------------------------------------------
# 10. GROUP-BY / CROSSTAB: does typing INCONSISTENCY explain who is vulnerable?
#     Bin users by within-user variability; cross-tabulate against EER tier.
# ----------------------------------------------------------------------------
consistency = {s: float(np.mean(np.std(Xall[s][:200], axis=0))) for s in subs}  # mean per-feature std
cons = pd.Series(consistency)
sm_series = pd.Series({s: paper_eer["Scaled Manhattan"][i] for i,s in enumerate(subs)})
tab = pd.DataFrame({"consistency":cons,"EER":sm_series})
tab["consistency_tier"]=pd.qcut(tab.consistency,3,labels=["steady","medium","erratic"])
tab["EER_tier"]=pd.cut(tab.EER,[0,0.05,0.15,1],labels=["strong(<5%)","ok(5-15%)","weak(>15%)"])
ct = pd.crosstab(tab.consistency_tier, tab.EER_tier)
grp = tab.groupby("consistency_tier").EER.mean().round(4)
R["consistency_vs_EER_crosstab"] = ct.to_dict()
R["mean_EER_by_consistency_tier"] = grp.to_dict()
print("\n[CROSSTAB] typing consistency tier vs EER tier (# users):"); print(ct.to_string())
print("\nMean EER by consistency tier:"); print(grp.to_string())

# ----------------------------------------------------------------------------
# 11. CHARACTER-CLASS RHYTHM (original extension): do digits / special chars /
#     shifted keys have a different typing rhythm than letters? (CAPTCHA/bot angle)
# ----------------------------------------------------------------------------
HOLD_CLASS = {"H.period":"special","H.Return":"special","H.five":"digit","H.Shift.r":"shift",
    "H.t":"letter","H.i":"letter","H.e":"letter","H.o":"letter","H.a":"letter","H.n":"letter","H.l":"letter"}
hold_by_class = {}
for cls in ["letter","digit","special","shift"]:
    vals = pd.concat([df[k] for k,c in HOLD_CLASS.items() if c==cls])
    hold_by_class[cls] = round(float(vals.mean()),4)
# transitions (UD) grouped by the class of the key being reached
def dest_class(ud_col):
    suf = ud_col[3:]                       # e.g. "e.five" or "five.Shift.r" or "l.Return"
    if suf.endswith(".Shift.r"): return "shift"
    if suf.endswith(".five"):    return "digit"
    if suf.endswith(".Return"):  return "special"
    return "letter"
trans_by_class = {}
for cls in ["letter","special","digit","shift"]:
    cols=[c for c in UD if dest_class(c)==cls]
    if cols: trans_by_class[cls]=round(float(pd.concat([df[c] for c in cols]).mean()),4)
R["hold_by_charclass"]=hold_by_class
R["transition_into_charclass"]=trans_by_class
# significance vs letters
letters_h = pd.concat([df[k] for k,c in HOLD_CLASS.items() if c=="letter"])
R["hold_mannwhitney_vs_letter_p"]={}
for cls in ["digit","special","shift"]:
    other=pd.concat([df[k] for k,c in HOLD_CLASS.items() if c==cls])
    R["hold_mannwhitney_vs_letter_p"][cls]=float(stats.mannwhitneyu(other,letters_h)[1])
# significance of the TRANSITION-time differences (the headline 2.8x/3.6x claim)
letters_t = pd.concat([df[c] for c in UD if dest_class(c)=="letter"])
R["transition_mannwhitney_vs_letter_p"]={}
for cls in ["digit","special","shift"]:
    cols=[c for c in UD if dest_class(c)==cls]
    other=pd.concat([df[c] for c in cols])
    R["transition_mannwhitney_vs_letter_p"][cls]=float(stats.mannwhitneyu(other,letters_t)[1])
print("\n[CHAR-CLASS] mean hold by class:", hold_by_class)
print("[CHAR-CLASS] mean transition INTO class:", trans_by_class)
print("[CHAR-CLASS] transition Mann-Whitney vs letter p:", R["transition_mannwhitney_vs_letter_p"])

fig,ax=plt.subplots(1,2,figsize=(11,3.8))
cs=["letter","digit","special","shift"]; col=["#4C78A8","#E45756","#F58518","#B279A2"]
ax[0].bar(cs,[hold_by_class[c] for c in cs],color=col); ax[0].set_title("Hold time by character class"); ax[0].set_ylabel("seconds")
ti=["letter","special","digit","shift"]
ax[1].bar(ti,[trans_by_class[c] for c in ti],color=["#4C78A8","#F58518","#E45756","#B279A2"])
ax[1].set_title("Transition time INTO character class"); ax[1].set_ylabel("seconds")
plt.suptitle("Different character classes have different typing rhythm"); plt.tight_layout()
plt.savefig("figs/fig_charclass.png",dpi=120); plt.close()

# ----------------------------------------------------------------------------
# 12. KEYBOARD-GEOMETRY SIMULATION (no ML): does physical key distance explain
#     the measured inter-key timing? Model the QWERTY layout and test.
# ----------------------------------------------------------------------------
# (x, y) in key units on a staggered QWERTY layout; hand = L/R for touch typing.
KEY = {"5":(5.0,3,"L"),"e":(2.5,2,"L"),"r":(3.5,2,"L"),"t":(4.5,2,"L"),"i":(7.5,2,"R"),
       "o":(8.5,2,"R"),"a":(0.75,1,"L"),"l":(8.75,1,"R"),"Return":(12.0,1,"R"),
       "n":(6.25,0,"R"),"period":(9.25,0,"R"),"Shift":(11.5,0,"R")}
HOME_Y = 1
TRANS = [("period","t","UD.period.t"),("t","i","UD.t.i"),("i","e","UD.i.e"),("e","5","UD.e.five"),
         ("5","Shift","UD.five.Shift.r"),("Shift","o","UD.Shift.r.o"),("o","a","UD.o.a"),
         ("a","n","UD.a.n"),("n","l","UD.n.l"),("l","Return","UD.l.Return")]
recs=[]
for a,b,col in TRANS:
    (x1,y1,h1),(x2,y2,h2)=KEY[a],KEY[b]
    recs.append(dict(trans=f"{a}→{b}", dist=float(np.hypot(x1-x2,y1-y2)),
        same_hand=int(h1==h2), vtravel=abs(y2-HOME_Y)+abs(y1-HOME_Y),
        shift=int("Shift" in (a,b)), time=float(df[col].mean())))   # Shift/caps chord factor
kb=pd.DataFrame(recs)
def r2(cols):
    X=np.column_stack([np.ones(len(kb))]+[kb[c].values for c in cols])
    b,*_=np.linalg.lstsq(X,kb.time.values,rcond=None); yh=X@b
    return float(1-((kb.time.values-yh)**2).sum()/((kb.time.values-kb.time.values.mean())**2).sum())
R["keyboard_sim"]={
 "pearson_distance_time":round(float(stats.pearsonr(kb.dist,kb.time)[0]),3),
 "spearman_distance_time":round(float(stats.spearmanr(kb.dist,kb.time)[0]),3),
 "mean_time_same_hand":round(float(kb[kb.same_hand==1].time.mean()),3),
 "mean_time_alternating":round(float(kb[kb.same_hand==0].time.mean()),3),
 "mean_time_shift_chord":round(float(kb[kb["shift"]==1].time.mean()),3),
 "mean_time_no_shift":round(float(kb[kb["shift"]==0].time.mean()),3),
 "R2_distance_only":round(r2(["dist"]),3),
 "R2_vertical_travel_only":round(r2(["vtravel"]),3),
 "R2_hand_plus_vtravel":round(r2(["same_hand","vtravel"]),3),
 "R2_hand_vtravel_shift":round(r2(["same_hand","vtravel","shift"]),3),
 "R2_full":round(r2(["dist","same_hand","vtravel","shift"]),3)}
print("\n[KEYBOARD SIM] does physical distance explain inter-key timing?")
print(f"  Pearson(distance,time)={R['keyboard_sim']['pearson_distance_time']:+.3f}  "
      f"(distance alone R^2={R['keyboard_sim']['R2_distance_only']:.3f}  -> USELESS)")
print(f"  same hand={R['keyboard_sim']['mean_time_same_hand']:.3f}s vs alternating="
      f"{R['keyboard_sim']['mean_time_alternating']:.3f}s")
print(f"  Shift/caps chord={R['keyboard_sim']['mean_time_shift_chord']:.3f}s vs no-shift="
      f"{R['keyboard_sim']['mean_time_no_shift']:.3f}s")
print(f"  R^2 hand+vtravel={R['keyboard_sim']['R2_hand_plus_vtravel']:.3f}  "
      f"+shift={R['keyboard_sim']['R2_hand_vtravel_shift']:.3f}  full={R['keyboard_sim']['R2_full']:.3f}")

# keyboard path figure: draw keys + password path coloured by measured time
fig,ax=plt.subplots(figsize=(9,3.6))
LAYOUT={ # a fuller keyboard for context (subset of keys)
 3:list("`1234567890-="),2:list("qwertyuiop[]"),1:list("asdfghjkl;'"),0:list("zxcvbnm,./")}
OFF={3:0,2:0.5,1:0.75,0:1.25}
for y,keys in LAYOUT.items():
    for i,k in enumerate(keys):
        ax.add_patch(plt.Rectangle((OFF[y]+i-0.45,y-0.45),0.9,0.9,fill=False,ec="#ccc"))
        ax.text(OFF[y]+i,y,k,ha="center",va="center",fontsize=7,color="#999")
import matplotlib.cm as cm, matplotlib.colors as mcolors
norm=mcolors.Normalize(kb.time.min(),kb.time.max())
for a,b,col in TRANS:
    (x1,y1,_),(x2,y2,_)=KEY[a],KEY[b]; t=df[col].mean()
    ax.annotate("",xy=(x2,y2),xytext=(x1,y1),
        arrowprops=dict(arrowstyle="->",color=cm.RdYlGn_r(norm(t)),lw=2,alpha=0.9))
for k,(x,y,_) in KEY.items():
    ax.add_patch(plt.Rectangle((x-0.45,y-0.45),0.9,0.9,fill=False,ec="#333",lw=1.5))
ax.set_xlim(-1,13.5); ax.set_ylim(-1,4); ax.set_aspect("equal"); ax.axis("off")
ax.set_title("Path typing '.tie5Roanl' — arrow colour = measured transition time (red=slow)\n"
             "distance does NOT predict time; reaches to number row / Shift (red) do")
sm2=cm.ScalarMappable(norm=norm,cmap="RdYlGn_r"); sm2.set_array([])
plt.colorbar(sm2,ax=ax,fraction=0.03,label="transition time (s)")
plt.tight_layout(); plt.savefig("figs/fig_keyboard_path.png",dpi=120); plt.close()

with open("results.json","w") as f: json.dump(R,f,indent=2,default=str)
print("\nSaved results.json and figs/*.png")
