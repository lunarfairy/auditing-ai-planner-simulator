"""Rebuild the analysis panel from the public OSF deposit of McKee et al. (2023), osf.io/8ahkg.

Usage:  python reconstruct.py --osf <dir with the OSF csv files> [--out panel.npz]

Inputs (CC-BY 4.0, McKee et al. 2023): {baseline,evaluation,validation}_cooperation_data.csv and
{baseline,evaluation,validation}_graph_struct_data.csv.  Outputs:
  panel.npz                           numeric arrays only (no pickled objects); see README data dictionary
  results/reconstruction_audit.json   agreement checks, counts and SHA-256 checksums of every input
  results/payoff_anomalies.csv        every human decision whose recorded payoff differs from the
                                      payoff implied by the edge log
  results/capital_constrained.csv     every human decision at which cooperation was infeasible

Reconstruction rules (each verified below):
  * Edge e of a 16-player game is the pair itertools.combinations(range(16), 2)[e].
  * Prev_Status is the tie status in force during the cooperation stage of round t.
  * Edge_Type ('C-C','C-D','D-D') encodes both endpoints' executed round-t actions, which identifies the
    executed action of every node, including imitation bots.
  * A recommended edge was accepted iff its status differs at t+1 (checked against baseline 'Accepted').
  * Capital before round t is the recorded post-round capital of round t-1 (1.00 in round 0).
    Cooperation is feasible iff c*k <= capital (McKee et al. SI, section A1, eq. 2).
"""
import argparse, hashlib, itertools, json, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--osf', default='osf')
ap.add_argument('--out', default='data/panel.npz')
ap.add_argument('--results-dir', default='results')
args = ap.parse_args()
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
os.makedirs(args.results_dir, exist_ok=True)
N, T, B, C_ = 16, 15, 0.10, 0.05
SRC = ['baseline', 'evaluation', 'validation']
COND_ORDER = ['Static network', 'Random rec.', 'Coop. clustering', 'GraphNet planner',
              'Encourag. planner', 'Neutral planner', 'Max. connectivity']
LAB = {'Max connectivity': 'Max. connectivity'}

files = [f'{s}_{k}_data.csv' for s in SRC for k in ('cooperation', 'graph_struct')]
sha = {f: hashlib.sha256(open(os.path.join(args.osf, f), 'rb').read()).hexdigest() for f in files}
COOP = pd.concat([pd.read_csv(os.path.join(args.osf, f'{s}_cooperation_data.csv')).assign(src=s) for s in SRC])
GR = pd.concat([pd.read_csv(os.path.join(args.osf, f'{s}_graph_struct_data.csv')).assign(src=s) for s in SRC])
for d in (COOP, GR):
    d['Condition'] = d.Condition.replace(LAB)
groups = sorted(GR.Group.unique()); G = len(groups); gidx = {g: k for k, g in enumerate(groups)}
garr = np.array(groups)
P = np.array(list(itertools.combinations(range(N), 2)))

A = np.zeros((G, T, N, N), np.int8); REC = np.zeros((G, T, N, N), np.int8); ACT = np.full((G, T, N), -1, np.int8)
for (g, rd), e in GR.groupby(['Group', 'Round']):
    k = gidx[g]; e = e.sort_values('Edge'); ij = P[e.Edge.values]
    A[k, rd, ij[:, 0], ij[:, 1]] = e.Prev_Status.values; A[k, rd, ij[:, 1], ij[:, 0]] = e.Prev_Status.values
    REC[k, rd, ij[:, 0], ij[:, 1]] = e.Recommendation.values; REC[k, rd, ij[:, 1], ij[:, 0]] = e.Recommendation.values
    Tm = np.full((N, N), '', object)
    for (i, j), et in zip(ij, e.Edge_Type.values):
        Tm[i, j] = Tm[j, i] = et
    a = np.full(N, -1)
    for i in range(N):
        row = [Tm[i, j] for j in range(N) if j != i]
        if 'C-C' in row: a[i] = 1
        elif 'D-D' in row: a[i] = 0
    for _ in range(3):
        for i in range(N):
            if a[i] < 0:
                for j in range(N):
                    if j != i and a[j] >= 0 and Tm[i, j] == 'C-D':
                        a[i] = 1 - a[j]; break
    ACT[k, rd] = a
audit = {'input_sha256': sha, 'n_groups': G, 'unresolved_actions': int((ACT < 0).sum())}

COND = np.array([COOP[COOP.Group == g].Condition.iloc[0] for g in groups])
CONDI = np.array([COND_ORDER.index(c) for c in COND], np.int8)
H = COOP.dropna(subset=['Cooperation']).copy(); H['k'] = H.Group.map(gidx)
HUM = np.zeros((G, T, N), bool); HUM[H.k, H.Round, H.Player] = True
CHOICE = np.full((G, T, N), -1, np.int8); CHOICE[H.k, H.Round, H.Player] = H.Cooperation.astype(int)
PAYREC = np.full((G, T, N), np.nan); PAYREC[H.k, H.Round, H.Player] = H.Payoff
CAPPOST = np.full((G, T, N), np.nan); CAPPOST[H.k, H.Round, H.Player] = H.Capital
deg = A.astype(int).sum(-1)
PAY = np.einsum('gtij,gtj->gti', A.astype(int), ACT.astype(int)) * B - C_ * deg * ACT   # payoff implied by edge log
CAP = np.ones((G, T, N))       # capital before round t: recorded for humans, recursion for bots
for t in range(1, T):
    rec_prev = CAPPOST[:, t - 1]
    CAP[:, t] = np.where(np.isfinite(rec_prev), rec_prev, CAP[:, t - 1] + PAY[:, t - 1])
need = C_ * deg
FEAS = ~(CAP + 1e-9 < need)                     # strictly infeasible -> cooperation unavailable
BOUND = np.isclose(CAP, need) & (deg > 0)       # capital exactly equal to the cooperation cost

hm = HUM
audit['n_participants'] = int(HUM.any(1).sum()); audit['n_human_decisions'] = int(HUM.sum())
audit['action_match_choice_vs_edgelog'] = float((CHOICE[hm] == ACT[hm]).mean())
audit['n_action_mismatch'] = int((CHOICE[hm] != ACT[hm]).sum())
okpay = np.isclose(PAYREC[hm], PAY[hm]); audit['payoff_match'] = float(okpay.mean()); audit['n_payoff_mismatch'] = int((~okpay).sum())
capok = np.isclose(CAPPOST[hm], (CAP + np.nan_to_num(PAYREC))[hm]); audit['capital_accounting_match'] = float(capok.mean())
audit['n_infeasible_human'] = int((~FEAS & hm).sum())
audit['n_infeasible_human_choosing_C'] = int((~FEAS & hm & (CHOICE == 1)).sum())
audit['infeasible_by_condition'] = {c: int((~FEAS & hm)[COND == c].sum()) for c in COND_ORDER}
audit['n_boundary_human'] = int((BOUND & hm).sum())
rows = []
for g, t, i in zip(*np.where(hm & ~np.isclose(np.nan_to_num(PAYREC, nan=-99), PAY))):
    rows.append({'group': int(garr[g]), 'condition': COND[g], 'round': int(t), 'player': int(i),
                 'recorded_payoff': PAYREC[g, t, i], 'edgelog_payoff': PAY[g, t, i], 'diff': PAYREC[g, t, i] - PAY[g, t, i],
                 'capital_before': CAP[g, t, i], 'cost_if_C': need[g, t, i]})
anom = pd.DataFrame(rows); anom.to_csv(os.path.join(args.results_dir, 'payoff_anomalies.csv'), index=False)
expl = []
for (g, t), x in anom.groupby(['group', 'round']):
    k = gidx[g]; j = np.where(BOUND[k, t] & hm[k, t] & (CHOICE[k, t] == 1))[0]
    # hypothesis: the boundary participant's cooperation was executed as defection in the payoff step
    a2 = ACT[k, t].astype(int).copy(); a2[j] = 0
    pay2 = B * A[k, t].astype(int) @ a2 - C_ * deg[k, t] * a2
    expl.append({'group': int(g), 'round': int(t), 'n_decisions': int(len(x)), 'boundary_players': j.tolist(),
                 'all_recorded_payoffs_explained': bool(np.allclose(pay2[hm[k, t]], PAYREC[k, t][hm[k, t]]))})
audit['payoff_anomaly_groups'] = expl
audit['action_mismatches'] = [{'group': int(garr[g]), 'round': int(t), 'player': int(i), 'choice': int(CHOICE[g, t, i]),
                               'edgelog': int(ACT[g, t, i]), 'capital': float(CAP[g, t, i]), 'cost': float(need[g, t, i])}
                              for g, t, i in zip(*np.where(hm & (CHOICE != ACT)))]
gi, ti, ii = np.where(hm & ~FEAS)
pd.DataFrame({'group': garr[gi], 'condition': COND[gi], 'round': ti, 'player': ii, 'degree': deg[gi, ti, ii],
              'capital_before': CAP[gi, ti, ii], 'cost_if_C': need[gi, ti, ii], 'choice': CHOICE[gi, ti, ii]}
             ).to_csv(os.path.join(args.results_dir, 'capital_constrained.csv'), index=False)
audit['unrecommended_tie_changes'] = int(((A[:, 1:] != A[:, :-1]) & (REC[:, :-1] == 0)).sum())
bg = GR[GR.src == 'baseline']; chk = []
for r_ in bg[(bg.Recommendation != 0) & bg.Accepted.notna() & (bg.Round < 14)].itertuples():
    k = gidx[r_.Group]; i, j = P[r_.Edge]
    chk.append(int(A[k, r_.Round + 1, i, j] != A[k, r_.Round, i, j]) == int(r_.Accepted))
audit['acceptance_inference_agreement'] = float(np.mean(chk)); audit['acceptance_records'] = len(chk)
BREL = np.full((G, T, N, 3), np.nan)
for r_ in COOP[COOP.src == 'baseline'].itertuples():
    BREL[gidx[r_.Group], r_.Round, r_.Player] = [r_.Num_Neighbors, r_.Num_Coop_Neighbors, r_.Frac_Coop_Neighbors]
dl = bg[(bg.Recommendation != 0) & bg.Deciding_Player.notna() & bg.Accepted.notna() & (bg.Round < 14)].copy()
dl['k'] = dl.Group.map(gidx)
DEC = dl[['k', 'Round', 'Edge', 'Recommendation', 'Deciding_Player', 'Referent_Player', 'Deciding_Player_Coop',
          'Referent_Player_Coop', 'Accepted']].values.astype(float)
audit['n_dec_records'] = int(len(DEC))
audit['dec_records_human_decider'] = int(HUM[DEC[:, 0].astype(int), DEC[:, 1].astype(int), DEC[:, 4].astype(int)].sum())
audit['bot_node_rounds'] = int((~HUM).sum()); audit['participants_ever_replaced'] = int(((~HUM).any(1) & HUM.any(1)).sum())
audit['nodes_never_human'] = int((~HUM.any(1)).sum())
np.savez_compressed(args.out, A=A, ACT=ACT, CHOICE=CHOICE, HUM=HUM, REC=REC, PAY=PAY, PAYREC=PAYREC, CAP=CAP,
                    FEAS=FEAS, BOUND=BOUND, CONDI=CONDI, GROUP=garr.astype(np.int32), BREL=BREL, DEC=DEC)
audit['panel_sha256'] = hashlib.sha256(open(args.out, 'rb').read()).hexdigest()
json.dump(audit, open(os.path.join(args.results_dir, 'reconstruction_audit.json'), 'w'), indent=1, default=float)
print(json.dumps({k: v for k, v in audit.items() if k not in ('input_sha256', 'action_mismatches')}, indent=1, default=float))
