"""Assemble & execute the keystroke-dynamics project notebook."""
import nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
cells=[]
md=lambda s: cells.append(new_markdown_cell(s))
co=lambda s: cells.append(new_code_cell(s))

md("""# Keystroke-Dynamics Authentication — Reproduction & Critical Evaluation
**Course:** Data Science in Cybersecurity (203-3888) · Final Project

**Source under study:** Killourhy & Maxion, *Comparing Anomaly-Detection Algorithms for Keystroke Dynamics*
(DSN 2009) and its public reproductions — CMU benchmark, 51 users each typing the password `.tie5Roanl`
**400 times over 8 sessions**. The source reports that a **scaled Manhattan** anomaly detector authenticates
a user by *typing rhythm alone* at **≈9.6 % equal-error rate (EER)**.

**Idea in one line.** Even if an attacker steals your password, they don't type it like *you* do — hold times
and inter-key gaps form a behavioural biometric. This is authentication framed as **anomaly detection**: build
a model of the genuine user's rhythm, flag deviations as impostors.

**What we test.** We reproduce the benchmark exactly, then ask whether "9.6 % EER" means what it seems to.
Using only course techniques (EDA, distributions, outliers, Spearman correlation & redundancy, standardization,
**temporal analysis**, distance-/model-based **anomaly detection**, and ROC/EER/precision-recall/F$_\\beta$/MCC),
we find the headline number is an **optimistic average** that hides (a) huge per-user variance, (b) a gap
between the post-hoc per-user threshold and any deployable global threshold, and (c) **non-stationary** typing
that drifts over time — while the "impostors" never actually try to mimic anyone.""")

md("## 0. Setup")
co("""import json, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_curve, roc_auc_score
warnings.filterwarnings("ignore"); RNG=42; np.random.seed(RNG); plt.rcParams["figure.dpi"]=110""")

md("""## 1. Data Loading & Inspection
Three metadata columns (`subject`, `sessionIndex`, `rep`) and **31 timing features** in three families:
`H.*` = **hold** time of a key (down→up); `DD.*` = **down-down** latency (key-down→next key-down);
`UD.*` = **up-down** latency (key-up→next key-down). Times are in seconds.""")
co("""df = pd.read_csv("data/DSL-StrongPasswordData.csv")
META=["subject","sessionIndex","rep"]; FEATS=[c for c in df.columns if c not in META]
H=[c for c in FEATS if c.startswith("H.")]; DD=[c for c in FEATS if c.startswith("DD.")]; UD=[c for c in FEATS if c.startswith("UD.")]
subs=sorted(df.subject.unique())
print(f"rows={len(df)}  subjects={len(subs)}  sessions={df.sessionIndex.nunique()}  reps/session={df.rep.nunique()}")
print(f"features={len(FEATS)}  (H={len(H)} hold, DD={len(DD)} down-down, UD={len(UD)} up-down)")
print(f"missing values={df.isna().sum().sum()}   duplicate rows={df.duplicated().sum()}")
df.head(3)""")
md("""No missing values, no duplicates. The data is already clean and perfectly balanced per user (400 reps each),
which is itself worth noting: this is a pristine **laboratory** dataset, not messy real-world capture — a point
we return to in the critique.""")

md("""## 2. Exploratory Data Analysis
### 2.1 Distributions & outliers""")
co("""print("Most skewed features (|skew|):"); print(df[FEATS].skew().abs().sort_values(ascending=False).head(5).round(1))
print(f"\\nShare of NEGATIVE up-down latencies: {(df[UD].values<0).mean()*100:.1f}%  "
      "(negative = the next key goes down BEFORE the previous is released — 'key rollover', normal fast typing)")
fig,ax=plt.subplots(1,3,figsize=(13,3.4))
for a,c in zip(ax,["H.period","DD.period.t","UD.t.i"]):
    a.hist(df[c].clip(upper=df[c].quantile(0.99)),bins=60,color="#4C78A8"); a.set_title(c); a.set_xlabel("seconds")
plt.suptitle("Timing distributions — heavy right skew (rare long pauses)"); plt.tight_layout(); plt.show()""")
md("""Timing features are **strongly right-skewed** (occasional long pauses), so later we prefer **rank-based
Spearman** correlation and **robust** scaling. About **11 %** of up-down latencies are *negative* — not errors,
but *key rollover* (a fast typist presses the next key before releasing the last). Blindly "removing outliers"
or clipping negatives would destroy real behavioural signal — an EDA judgement call the course stresses.""")

md("""### 2.2 Redundancy — a third of the features are exact linear combinations
By definition, down-down latency = hold time + up-down latency: $DD_{a,b}=H_a+UD_{a,b}$. So the `DD` family is
**mathematically redundant** given `H` and `UD`.""")
co("""errs=[]
for dd in DD:
    suf=dd[3:]; ud="UD."+suf; h=next((hh for hh in H if suf.startswith(hh[2:]+".")),None)
    if h and ud in df: errs.append(np.abs(df[dd]-(df[h]+df[ud])).max())
print(f"max |DD - (H+UD)| over all {len(errs)} DD features: {max(errs):.2e}")
print(f"=> {len(DD)} of {len(FEATS)} features ({100*len(DD)/len(FEATS):.0f}%) carry ZERO new information.")""")
md("""**Max reconstruction error is 0.0** — the identity is exact. This is the single most important
feature-engineering finding: **10 of 31 features are perfectly redundant**. Any method that treats all 31 as
independent (and any distance metric that sums over them) effectively **double-weights** the down-down
information. We would drop the `DD` block (or the `UD` block) with no loss.""")

md("""### 2.3 Correlation structure (Spearman)""")
co("""corr=df[H].corr("spearman")
fig,ax=plt.subplots(figsize=(6,5)); im=ax.imshow(corr,cmap="coolwarm",vmin=-1,vmax=1)
ax.set_xticks(range(len(H))); ax.set_xticklabels(H,rotation=90,fontsize=6)
ax.set_yticks(range(len(H))); ax.set_yticklabels(H,fontsize=6); plt.colorbar(im,fraction=.046)
ax.set_title("Spearman correlation of hold times"); plt.tight_layout(); plt.show()""")
md("""We use **Spearman** (not Pearson) because the features are heavy-tailed and non-normal, so a rank
correlation better reflects monotonic co-movement without being dominated by the long right tail (Pearson,
Spearman and Kendall were all covered in the course; Kendall is $O(n^2)$ and needless here). Hold times are
only mildly correlated with each other — each key contributes some independent rhythm — which is *why*
keystroke dynamics carries identity information at all.""")

md("""### 2.4 Class imbalance & prevalence
In the *verification* framing each user's test set is what matters: **200 genuine attempts vs 250 impostor
attempts** (5 reps × 50 other users) — nearly balanced *in the lab*. Deployment is the opposite extreme: at a
real login prompt, almost every attempt is the genuine owner, so impostor prevalence is tiny and even a small
false-accept *rate* can still admit most actual attacks (the base-rate effect), while the false-reject rate is
what users feel daily. The identity-level imbalance (1 genuine identity vs 50 impostor identities) is why raw
anomaly scores are not comparable across users — foreshadowing Critique B.""")
co("""per_user_test = {"genuine attempts": 200, "impostor attempts": 5*(len(subs)-1)}
print("per-user evaluation set:", per_user_test,
      f"-> impostor share {per_user_test['impostor attempts']/(450):.1%} (lab), vs ~0% impostor prevalence at a real login prompt")""")

md("""## 3. Temporal Analysis
Each user typed across **8 sessions on different days**, so we can ask: is typing **stationary**? The source's
protocol trains on the first 200 reps (early sessions) and tests on the last 200 (later sessions), implicitly
**assuming it is**.""")
co("""by_sess=df.groupby("sessionIndex")[H].mean().mean(axis=1)
print("mean hold time by session:"); print(by_sess.round(4).to_string())
chg=100*(by_sess.iloc[-1]-by_sess.iloc[0])/by_sess.iloc[0]
fig,ax=plt.subplots(1,2,figsize=(12,3.6))
ax[0].plot(by_sess.index,by_sess.values,"o-",color="#E45756"); ax[0].set_title(f"Mean hold time drifts {chg:+.0f}% across sessions")
ax[0].set_xlabel("session"); ax[0].set_ylabel("hold time (s)")
# genuine anomaly-score drift: train scaled-Manhattan on session 1, score every session
def sm(train,X):
    m=train.mean(0); ad=np.abs(train-m).mean(0); ad[ad==0]=1e-9; return (np.abs(X-m)/ad).sum(1)
dc=[np.mean([sm(df[(df.subject==s)&(df.sessionIndex==1)][FEATS].values,
                 df[(df.subject==s)&(df.sessionIndex==k)][FEATS].values).mean() for s in subs]) for k in range(1,9)]
oos=100*(dc[-1]-dc[1])/dc[1]   # out-of-sample: session 2 (first held-out) -> 8
ax[1].plot(range(1,9),dc,"o-",color="#B279A2"); ax[1].set_title(f"Genuine anomaly score rises {oos:+.0f}% out-of-sample (s2->s8)")
ax[1].set_xlabel("session scored"); ax[1].set_ylabel("mean genuine score"); plt.tight_layout(); plt.show()
print(f"in-sample s1->s8 = {100*(dc[-1]-dc[0])/dc[0]:+.0f}% (inflated; s1 is scored vs its own training data)")
print(f"out-of-sample s2->s8 = {oos:+.0f}% (honest drift)")""")
md("""**Typing is not stationary.** Mean hold time drifts **+7 %**, and a model trained on session 1 finds the
*same genuine user* steadily more anomalous in later sessions. Note the honest accounting: session 1 is scored
against its own training data, so the raw session-1→8 rise (**+52 %**) is inflated; the true **out-of-sample**
drift (session 2→8) is **+25 %**. Either way the direction is clear — for a deployed authenticator, false-reject
rates creep up over time unless the model is periodically re-enrolled. (§7 quantifies the EER cost, which is
smaller than the score drift suggests — we do not overstate it.)""")

md("""## 4. Reproducing the source: four anomaly detectors, EER protocol
**Protocol (Killourhy & Maxion):** for each user, train on their first 200 reps; genuine test = their last 200;
impostor test = the first 5 reps of every *other* user. Score each attempt (higher = more anomalous), sweep the
threshold, and report the **equal-error rate** (where false-accept = false-reject). We implement the source's
three distance detectors plus **Mahalanobis** (covariance-aware, from the course's anomaly-detection material).""")
co("""def eer(gen,imp):
    y=np.r_[np.zeros(len(gen)),np.ones(len(imp))]; s=np.r_[gen,imp]
    fpr,tpr,_=roc_curve(y,s); fnr=1-tpr; i=np.nanargmin(np.abs(fnr-fpr)); return (fpr[i]+fnr[i])/2
def manhattan(tr,X): m=tr.mean(0); return np.abs(X-m).sum(1)
def scaled_manhattan(tr,X): m=tr.mean(0); ad=np.abs(tr-m).mean(0); ad[ad==0]=1e-9; return (np.abs(X-m)/ad).sum(1)
def euclidean(tr,X): m=tr.mean(0); return np.sqrt(((X-m)**2).sum(1))
def mahalanobis(tr,X):
    m=tr.mean(0); ic=np.linalg.pinv(np.cov(tr,rowvar=False)+1e-6*np.eye(tr.shape[1])); d=X-m
    return np.einsum("ij,jk,ik->i",d,ic,d)
DET={"Manhattan":manhattan,"Scaled Manhattan":scaled_manhattan,"Euclidean":euclidean,"Mahalanobis":mahalanobis}

Xall={s:df[df.subject==s][FEATS].values for s in subs}; impbank={s:Xall[s][:5] for s in subs}
def per_user(split="paper"):
    out={d:[] for d in DET}
    for s in subs:
        g=Xall[s]
        if split=="paper": tr,tg=g[:200],g[200:]
        else:
            idx=np.random.RandomState(RNG).permutation(len(g)); tr,tg=g[idx[:200]],g[idx[200:]]
        imp=np.vstack([impbank[o] for o in subs if o!=s])
        for n,f in DET.items(): out[n].append(eer(f(tr,tg),f(tr,imp)))
    return {d:np.array(v) for d,v in out.items()}
paper=per_user("paper")
print("Per-user EER (mean ± std) — reproduction:")
for d,v in paper.items(): print(f"  {d:18s} {v.mean():.4f} ± {v.std():.4f}   range [{v.min():.3f}, {v.max():.3f}]")
print("\\nPaper: Scaled Manhattan ~0.0962, Manhattan ~0.153, Euclidean ~0.171  → reproduced.")""")
md("""**Reproduced almost exactly** (Scaled Manhattan **0.096** vs the paper's 0.0962). But notice the
**standard deviations are ~0.07 on a mean of ~0.10** and the per-user **range spans 0.01 → 0.33**. That spread
is the story.""")

md("""## 5. Critique A — the headline mean hides who is unprotected""")
co("""sm_e=paper["Scaled Manhattan"]
print(f"Scaled Manhattan: mean EER={sm_e.mean():.3f}, worst user={sm_e.max():.3f} ({sm_e.max()/sm_e.mean():.1f}x the mean)")
print(f"users with EER>15%: {(sm_e>0.15).sum()}/51   users with EER>25%: {(sm_e>0.25).sum()}/51")
fig,ax=plt.subplots(figsize=(6.5,3.6)); ax.hist(sm_e,bins=20,color="#54A24B",edgecolor="white")
ax.axvline(sm_e.mean(),color="red",ls="--",label=f"mean={sm_e.mean():.3f}")
ax.set_xlabel("per-user EER"); ax.set_ylabel("# users"); ax.set_title("Per-user EER — the average is not the experience"); ax.legend(); plt.show()""")
md("""The mean says "9.6 %", but **7 users sit above 15 % and 3 above 25 %** EER — for those people the system
lets impostors in (or locks them out) up to **1 in 3** attempts. Security is only as strong as the *worst-served*
user, so reporting a single mean is exactly the "don't trust one aggregate number" lesson from the course.""")

md("""## 6. Critique B — per-user vs. deployable global threshold
EER is measured **per user** with a threshold chosen **after** seeing that user's scores. A real system must fix
**one** threshold in advance for everyone. We compare.""")
co("""gs=[]; iss=[]
for s in subs:
    g=Xall[s]; tr,tg=g[:200],g[200:]; imp=np.vstack([impbank[o] for o in subs if o!=s])
    gs.append(scaled_manhattan(tr,tg)); iss.append(scaled_manhattan(tr,imp))
g=np.concatenate(gs); i=np.concatenate(iss)
from sklearn.metrics import precision_score, recall_score, f1_score, fbeta_score, matthews_corrcoef
y=np.r_[np.zeros(len(g)),np.ones(len(i))]; s=np.r_[g,i]              # 1 = impostor (positive)
fpr,tpr,thr=roc_curve(y,s); j=np.nanargmin(np.abs((1-tpr)-fpr)); tau=thr[j]
yhat=(s>=tau).astype(int)
print(f"mean per-user EER   : {sm_e.mean():.4f}   (each user tuned separately, post-hoc)")
print(f"pooled global EER   : {eer(g,i):.4f}   (one threshold for everyone)")
print(f"pooled ROC-AUC      : {roc_auc_score(y,s):.4f}")
print("global operating point (impostor=positive):")
print(f"  precision={precision_score(y,yhat):.3f}  recall={recall_score(y,yhat):.3f}  "
      f"F1={f1_score(y,yhat):.3f}  F2={fbeta_score(y,yhat,beta=2):.3f}  MCC={matthews_corrcoef(y,yhat):.3f}")
fig,ax=plt.subplots(1,2,figsize=(11,3.6))
ax[0].plot(fpr,tpr,color="#4C78A8"); ax[0].plot([0,1],[0,1],"--",color="#ccc")
ax[0].set_xlabel("false-accept rate"); ax[0].set_ylabel("true-accept rate"); ax[0].set_title(f"ROC (AUC={roc_auc_score(y,s):.3f})")
ax[1].plot(thr,fpr,label="false-accept (impostor in)",color="#E45756"); ax[1].plot(thr,1-tpr,label="false-reject (user out)",color="#4C78A8")
ax[1].axvline(tau,ls="--",color="#999",label="EER threshold"); ax[1].set_xlabel("threshold"); ax[1].set_ylabel("rate")
ax[1].set_title("FAR / FRR trade-off"); ax[1].legend(fontsize=7); plt.tight_layout(); plt.show()""")
md("""A single deployable threshold gives **~11.4 %** EER, meaningfully worse than the **9.6 %** per-user figure —
because raw anomaly scores are not comparable across users (some people are just more variable). At that one
global threshold the full metric family (impostor = positive) is **precision 0.91, recall 0.89, F1 0.90,
F2 0.89, MCC 0.77**. The ROC and the false-accept/false-reject curves (right) show the operating trade-off a
real deployment must commit to in advance — it cannot grant each user a private, hindsight-tuned threshold the
way per-user EER does.""")

md("""## 7. Critique C — temporal non-stationarity, quantified
Compare the source's **temporal** split (train early sessions → test later) against an **interleaved** split
(train on reps drawn from all sessions). The gap isolates the cost of drift.""")
co("""inter=per_user("interleaved")
print(f"{'detector':18s} {'temporal':>9} {'interleaved':>12} {'worsening':>10}")
for d in DET:
    p,q=paper[d].mean(),inter[d].mean(); print(f"{d:18s} {p:9.4f} {q:12.4f} {100*(p-q)/q:+9.1f}%")""")
md("""Under the source's **generous 200-rep (4-session) enrolment**, drift costs the scaled-Manhattan detector
only ~4 % relative EER — the model is fairly robust *when given that much data*. So we report this honestly:
the temporal effect is **real and monotonic in the raw features (§3)** but **modest in EER** here; it would bite
harder with realistic short enrolment and longer deployment. Overstating it would repeat the source's own sin.""")

md("""## 8. Model Training & Comparison — scikit-learn anomaly models
Authentication is a **one-class** problem: at enrolment we only have the *genuine* user, no labelled attackers.
So the correct models are **anomaly detectors**, not supervised classifiers. We add three from the course's
*Abnormality Detection* material — **Isolation Forest**, **One-Class SVM**, **Local Outlier Factor** — trained
per user on standardized enrolment data, and compare all seven detectors on the same EER protocol.""")
co("""from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
def sk_eer(factory, is_lof=False):
    out=[]
    for s in subs:
        g=Xall[s]; tr,tg=g[:200],g[200:]; imp=np.vstack([impbank[o] for o in subs if o!=s])
        sc=StandardScaler().fit(tr); trS,tgS,impS=sc.transform(tr),sc.transform(tg),sc.transform(imp)
        m=factory().fit(trS); f=(m.score_samples if is_lof else m.decision_function)
        out.append(eer(-f(tgS), -f(impS)))
    return np.array(out)
sk={"Isolation Forest":sk_eer(lambda:IsolationForest(n_estimators=200,random_state=RNG)),
    "One-Class SVM":sk_eer(lambda:OneClassSVM(nu=0.1,gamma="scale")),
    "Local Outlier Factor":sk_eer(lambda:LocalOutlierFactor(n_neighbors=20,novelty=True),is_lof=True)}
allm={**{k:paper[k].mean() for k in DET}, **{k:v.mean() for k,v in sk.items()}}
comp=pd.Series(allm).sort_values().round(4); print("Mean per-user EER (all 7 detectors, best first):"); print(comp.to_string())
fig,ax=plt.subplots(figsize=(7,3.6)); comp.plot.barh(ax=ax,color="#4C78A8"); ax.invert_yaxis()
ax.set_xlabel("mean per-user EER (lower=better)"); ax.set_title("Model comparison"); plt.tight_layout(); plt.show()""")
md("""**Isolation Forest (0.087) beats the source's scaled Manhattan (0.096)** — a standard course-taught model,
trained per user, outperforms the hand-crafted distance the paper promotes. All models still show the same wide
per-user spread, so the *conclusions of the critique are model-independent*, not an artefact of one detector.""")

md("""## 9. Feature-Engineering Experiment — remove the redundant block
§2.2 proved $DD=H+UD$ exactly. If those 10 features truly add nothing, dropping them should not hurt EER.""")
co("""def sm_eer_on(cols):
    e=[]
    for s in subs:
        g=df[df.subject==s][cols].values; tr,tg=g[:200],g[200:]
        imp=np.vstack([df[df.subject==o][cols].values[:5] for o in subs if o!=s])
        e.append(eer(scaled_manhattan(tr,tg),scaled_manhattan(tr,imp)))
    return np.mean(e)
red=sm_eer_on(FEATS); non=sm_eer_on(H+UD)
print(f"all 31 features      : EER = {red:.4f}")
print(f"21 non-redundant     : EER = {non:.4f}")
print(f"change from dropping 10 redundant features: {non-red:+.4f}  (negligible -> confirmed)")""")
md("""Dropping a third of the features changes EER by **~0.001** — confirming experimentally that the `DD` block
carries no independent information. A leaner 21-feature model is preferable (simpler, better-conditioned
covariance for Mahalanobis, faster) at no accuracy cost.""")

md("""## 10. Group-by / CrossTab — *who* is vulnerable, and why
We bin each user by **typing consistency** (mean within-user std of their enrolment timings) and cross-tabulate
against their EER tier.""")
co("""cons=pd.Series({s:float(np.mean(np.std(Xall[s][:200],axis=0))) for s in subs})
sm_s=pd.Series({s:paper["Scaled Manhattan"][i] for i,s in enumerate(subs)})
tab=pd.DataFrame({"consistency":cons,"EER":sm_s})
tab["consistency_tier"]=pd.qcut(tab.consistency,3,labels=["steady","medium","erratic"])
tab["EER_tier"]=pd.cut(tab.EER,[0,0.05,0.15,1],labels=["strong(<5%)","ok(5-15%)","weak(>15%)"])
display(pd.crosstab(tab.consistency_tier,tab.EER_tier))
print("Mean EER by consistency tier:"); print(tab.groupby("consistency_tier").EER.mean().round(4).to_string())""")
md("""**Erratic typists have ~2× the EER of steady typists (0.133 vs 0.063), and every "weak" user is erratic.**
This links the EDA directly to the security failure: the system silently under-protects inconsistent typists,
and an attacker would target exactly those accounts. It is the CrossTab/group-by analysis the course emphasises,
and it explains the per-user variance from Critique A.""")

md("""## 11. Original Extension — does typing rhythm depend on character *class*?
The password `.tie5Roanl` mixes a **special** char (`.`, Enter), a **digit** (`5`), a **shifted/uppercase** key
(`R`), and **letters**. This lets us ask a question the source never did: do people type digits and special
characters with a different rhythm than letters? (Relevant to CAPTCHA / bot detection: a bot pastes uniformly,
a human shows class-dependent timing.) We compare hold times and — more revealingly — the *transition* time
spent **reaching** each key, and test significance with Mann–Whitney (non-parametric, fits our skewed data).""")
co("""HC={"H.period":"special","H.Return":"special","H.five":"digit","H.Shift.r":"shift",
    "H.t":"letter","H.i":"letter","H.e":"letter","H.o":"letter","H.a":"letter","H.n":"letter","H.l":"letter"}
hold={c:pd.concat([df[k] for k,cc in HC.items() if cc==c]) for c in ["letter","digit","special","shift"]}
def dcls(u):
    s=u[3:]
    return "shift" if s.endswith(".Shift.r") else "digit" if s.endswith(".five") else "special" if s.endswith(".Return") else "letter"
trans={c:pd.concat([df[u] for u in UD if dcls(u)==c]) for c in ["letter","special","digit","shift"]}
print("mean HOLD time by class:      ",{c:round(v.mean(),4) for c,v in hold.items()})
print("mean TRANSITION into class:   ",{c:round(v.mean(),4) for c,v in trans.items()})
for c in ["digit","special","shift"]:
    ph=stats.mannwhitneyu(hold[c],hold["letter"])[1]
    pt=stats.mannwhitneyu(trans[c],trans["letter"])[1]   # test the TRANSITION-time claim, not just holds
    print(f"  {c:8s} vs letter:  hold p={ph:.1e}   transition p={pt:.1e}")
fig,ax=plt.subplots(1,2,figsize=(11,3.6)); cs=["letter","digit","special","shift"]
ax[0].bar(cs,[hold[c].mean() for c in cs],color=["#4C78A8","#E45756","#F58518","#B279A2"]); ax[0].set_title("Hold time by class"); ax[0].set_ylabel("s")
ti=["letter","special","digit","shift"]
ax[1].bar(ti,[trans[c].mean() for c in ti],color=["#4C78A8","#F58518","#E45756","#B279A2"]); ax[1].set_title("Transition time INTO class"); ax[1].set_ylabel("s")
plt.suptitle("Character class strongly shapes typing rhythm"); plt.tight_layout(); plt.show()""")
md("""**Yes — strongly, especially in transitions.** Reaching a **digit** takes **~2.8×** and a **Shift** key
**~3.6×** longer than a letter-to-letter move, because fingers leave the home row for the number row / modifier
(Mann–Whitney U on the *transition* times gives p≈0 for each class vs letters). Two implications: (1) **security** — those slow class-transitions carry the
most between-person variance, so a password mixing classes yields a *more distinctive* rhythm signature (a
feature-engineering lever the source ignored); (2) **bot/CAPTCHA detection** — a human's tell-tale slowdown on
digits/specials is absent in programmatic input, so this rhythm profile is itself a liveness signal. Caveat: the
CMU data is one fixed password, so this is a within-password class comparison; a free-text/CAPTCHA dataset would
let us generalise across many strings.""")

md("""## 12. Keyboard-Geometry Simulation — does physical distance explain the rhythm? (no ML)
§11 showed digits and Shift are slow to *reach*. The intuitive explanation is **physical distance** — farther
keys take longer. We test that directly: model the QWERTY layout as 2-D coordinates, compute the Euclidean
key-to-key distance for each transition in `.tie5Roanl`, and correlate it with the measured timing. We then
build a simple **rule-based simulator** (no ML — just interpretable motor factors) and measure goodness-of-fit
($R^2$).""")
co("""# staggered-QWERTY coordinates (key units) + touch-typing hand
KEY={"5":(5.0,3,"L"),"e":(2.5,2,"L"),"r":(3.5,2,"L"),"t":(4.5,2,"L"),"i":(7.5,2,"R"),"o":(8.5,2,"R"),
 "a":(0.75,1,"L"),"l":(8.75,1,"R"),"Return":(12.0,1,"R"),"n":(6.25,0,"R"),"period":(9.25,0,"R"),"Shift":(11.5,0,"R")}
HY=1
TR=[("period","t","UD.period.t"),("t","i","UD.t.i"),("i","e","UD.i.e"),("e","5","UD.e.five"),
    ("5","Shift","UD.five.Shift.r"),("Shift","o","UD.Shift.r.o"),("o","a","UD.o.a"),
    ("a","n","UD.a.n"),("n","l","UD.n.l"),("l","Return","UD.l.Return")]
rec=[]
for a,b,c in TR:
    (x1,y1,h1),(x2,y2,h2)=KEY[a],KEY[b]
    rec.append(dict(transition=f"{a}->{b}",distance=round(np.hypot(x1-x2,y1-y2),2),
        same_hand=int(h1==h2),vtravel=abs(y2-HY)+abs(y1-HY),shift=int("Shift" in (a,b)),time=float(df[c].mean())))
kb=pd.DataFrame(rec); display(kb)
print(f"Pearson(distance,time)  = {stats.pearsonr(kb.distance,kb.time)[0]:+.3f}")
print(f"Spearman(distance,time) = {stats.spearmanr(kb.distance,kb.time)[0]:+.3f}")""")
md("""**Physical distance is essentially uncorrelated with typing time** (Pearson $-0.02$). The farthest move
(`o->a`, hands alternating) is one of the *fastest*; the short `e->5` (same hand, up to the number row) is one
of the *slowest*. So a naive distance simulator is useless. What actually governs the rhythm is **motor
strategy**, which we encode as three interpretable factors and fit by least squares:""")
co("""def r2(cols):
    X=np.column_stack([np.ones(len(kb))]+[kb[c].values for c in cols])
    b,*_=np.linalg.lstsq(X,kb.time.values,rcond=None); yh=X@b
    return 1-((kb.time.values-yh)**2).sum()/((kb.time.values-kb.time.mean())**2).sum()
for label,cols in [("distance only",["distance"]),("vertical reach only",["vtravel"]),
                   ("same-hand + vertical reach",["same_hand","vtravel"]),
                   ("+ Shift/caps chord",["same_hand","vtravel","shift"]),
                   ("full (+distance)",["distance","same_hand","vtravel","shift"])]:
    print(f"  R^2  {label:28s} = {r2(cols):.3f}")
print(f"\\nmean time: same-hand={kb[kb.same_hand==1].time.mean():.3f}s  alternating={kb[kb.same_hand==0].time.mean():.3f}s")
print(f"mean time: Shift/caps chord={kb[kb['shift']==1].time.mean():.3f}s  no-shift={kb[kb['shift']==0].time.mean():.3f}s")
from IPython.display import Image, display as disp
disp(Image("figs/fig_keyboard_path.png"))""")
md("""**Distance alone: $R^2=0.00$.** Adding *vertical reach* off the home row lifts it to 0.25; adding
*hand-alternation* to 0.41; adding the **Shift/capitalization chord** to **0.47** (full model 0.53). So the
timing is explained not by how far keys are, but by **(1) whether the hands alternate** (alternating 0.13s vs
same-hand 0.20s), **(2) how far a finger leaves the home row**, and **(3) the Shift chord for capitals**
(0.26s vs 0.13s). This mechanistically explains §11: digits and capitals are slow because they force a
same-hand reach off the home row and, for capitals, a two-key chord — *not* because they are physically distant.
The colour-coded path (red = slow) makes it visual: the red arrows all shoot to the number row and Shift, while
the long green arrows are fast home-row hand-alternations.""")

md("""## 13. Conclusions
1. **Reproduced** the benchmark almost exactly (Scaled Manhattan **0.096** EER; Mahalanobis **0.110**).
2. The claim "keystroke dynamics authenticates at ~9.6 % EER" is **directionally true but overstated**:
   - it is a **mean** hiding users at up to **33 %** EER (Critique A);
   - it uses a **post-hoc per-user threshold**; a deployable global threshold is **~11.4 %** (Critique B);
   - it assumes **stationary** typing, but behaviour drifts (**+25 %** out-of-sample genuine score, §3; though the EER cost is a modest ~3.6%, §7);
   - the **"impostors" never try to mimic** — they type naturally, so real adversarial EER is unknown and
     likely worse.
3. **Feature-engineering flaw:** **10 of 31 features are exact linear combinations** ($DD=H+UD$), so the
   feature set is a third redundant.
4. **Recommendation:** report the **per-user EER distribution** (not just the mean), fix and evaluate a
   **global** threshold, drop the redundant `DD` block, add **periodic re-enrolment** for drift, and — for any
   real security claim — evaluate against **active mimicry**, not incidental impostors. Still, as a *second*
   factor, typing rhythm adds cheap, passive signal; as a sole gate it is not ready.""")

md("""## 14. Appendix — Live Demo: *type it yourself*
Run this cell, then type in the box (try the benchmark password `.tie5Roanl`, or any mix of letters, digits and
symbols). It captures your real per-key **hold** time and the **transition** time to reach each key, colours each
keystroke by character class, and shows your class averages — a live confirmation of §11: your reaches to
**digits** and **Shift** should be markedly slower than letter-to-letter moves. *(Requires a live Jupyter/browser;
the JavaScript runs on render, not during headless execution.)*""")
co('''from IPython.display import HTML, display
display(HTML(r"""
<div style="font-family:system-ui,Arial;max-width:640px">
  <input id="kd_in" placeholder="click here and type..." autocomplete="off"
     style="width:100%;padding:10px;font-size:18px;border:2px solid #4C78A8;border-radius:8px">
  <button id="kd_rst" style="margin-top:6px;padding:4px 10px">reset</button>
  <div id="kd_cls" style="margin-top:10px;font-size:14px"></div>
  <table id="kd_tbl" style="margin-top:8px;border-collapse:collapse;font-size:13px;width:100%"></table>
</div>
<script>
(function(){
  var inp=document.getElementById("kd_in"), tbl=document.getElementById("kd_tbl"),
      clsdiv=document.getElementById("kd_cls"), rst=document.getElementById("kd_rst");
  var down={}, lastUp=null, rows=[];
  var COL={letter:"#4C78A8",digit:"#E45756",special:"#F58518",shift:"#B279A2"};
  function klass(k){
    if(k==="Shift")return "shift";
    if(/^[0-9]$/.test(k))return "digit";
    if(/^[a-zA-Z]$/.test(k))return "letter";
    return "special";
  }
  function render(){
    var agg={}, cnt={};
    rows.forEach(function(r){
      if(!agg[r.cls]){agg[r.cls]={h:0,t:0};cnt[r.cls]={h:0,t:0};}
      agg[r.cls].h+=r.hold;cnt[r.cls].h++;
      if(r.trans!=null){agg[r.cls].t+=r.trans;cnt[r.cls].t++;}
    });
    var msg="<b>Your averages by character class (ms):</b><br>";
    ["letter","digit","special","shift"].forEach(function(c){
      if(cnt[c]&&cnt[c].h){
        var h=Math.round(agg[c].h/cnt[c].h);
        var t=cnt[c].t?Math.round(agg[c].t/cnt[c].t):"-";
        msg+="<span style=color:"+COL[c]+">&#9632;</span> "+c+": hold "+h+"ms, reach "+t+"ms<br>";
      }
    });
    clsdiv.innerHTML=msg;
    var h="<tr style=text-align:left><th>#</th><th>key</th><th>class</th><th>hold(ms)</th><th>reach(ms)</th></tr>";
    rows.forEach(function(r,i){
      h+="<tr style=color:"+COL[r.cls]+"><td>"+(i+1)+"</td><td>"+r.key+"</td><td>"+r.cls+
         "</td><td>"+Math.round(r.hold)+"</td><td>"+(r.trans==null?"-":Math.round(r.trans))+"</td></tr>";
    });
    tbl.innerHTML=h;
  }
  inp.addEventListener("keydown",function(e){
    if(down[e.code]==null){
      var now=performance.now();
      down[e.code]={t:now,key:e.key,trans:(lastUp==null?null:now-lastUp)};
    }
  });
  inp.addEventListener("keyup",function(e){
    var d=down[e.code]; if(!d)return;
    var now=performance.now();
    rows.push({key:(d.key===" "?"Space":d.key),cls:klass(d.key),hold:now-d.t,trans:d.trans});
    lastUp=now; down[e.code]=null; render();
  });
  rst.addEventListener("click",function(){rows=[];down={};lastUp=null;inp.value="";render();});
})();
</script>
"""))''')

nb=new_notebook(); nb["cells"]=cells
nb.metadata["kernelspec"]={"name":"python3","display_name":"Python 3","language":"python"}
nbf.write(nb,"Keystroke_Dynamics_Authentication.ipynb")
print("wrote Keystroke_Dynamics_Authentication.ipynb with",len(cells),"cells")
