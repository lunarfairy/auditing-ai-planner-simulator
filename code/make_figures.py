"""Render all main and Extended Data figures and their source data.

Usage: python code/make_figures.py [results_dir] [tables_dir] [fig_dir] [panel_path]
Needs: panel.npz, results/*.json, tables/paper_numbers.json (from make_tables.py). Dependencies: numpy, scipy, pandas, matplotlib, torch.
Every plotted value is also written to <fig_dir>/source_data/<Figure>_<panel>.csv.
"""
import os, sys, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

RES = sys.argv[1] if len(sys.argv) > 1 else 'results'
TAB = sys.argv[2] if len(sys.argv) > 2 else 'tables'
FIG = sys.argv[3] if len(sys.argv) > 3 else 'figures'
os.makedirs(FIG, exist_ok=True); SD = os.path.join(FIG, 'source_data'); os.makedirs(SD, exist_ok=True)
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'font.size': 7,
                     'axes.titlesize': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6, 'ytick.labelsize': 6, 'legend.fontsize': 6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                     'ytick.major.width': 0.6, 'lines.linewidth': 1.0, 'pdf.fonttype': 42, 'savefig.dpi': 400, 'axes.titlelocation': 'left'})
MM = 1 / 25.4
CONDS = ['Static network', 'Random rec.', 'Coop. clustering', 'GraphNet planner', 'Encourag. planner', 'Neutral planner', 'Max. connectivity']
SHORT = ['static', 'random', 'clustering', 'graphnet', 'encouragement', 'neutral', 'maxconn']
LAB = ['Static', 'Random rec.', 'Clustering', 'GraphNet', 'Encouragement', 'Neutral', 'Max. conn.']
COL = ['#7f7f7f', '#9e7bb5', '#4daf4a', '#1f5aa6', '#56b4e9', '#e69f00', '#b2182b']
NUM = json.load(open(f'{TAB}/paper_numbers.json'))


def load(n):
    return json.load(open(f'{RES}/{n}.json'))['results']


def letter(ax, s, x=-0.16, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='left')


def tci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; n = len(x)
    from scipy.stats import t
    return x.mean(), (t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan)


import models as M
PANEL_PATH = sys.argv[4] if len(sys.argv) > 4 else M.default_panel_path()
D = np.load(PANEL_PATH); A = D['A'].astype(int); ACT = D['ACT'].astype(int); CH = D['CHOICE'].astype(float); HUM = D['HUM']
PAYREC = D['PAYREC']; CI = D['CONDI']; CH[~HUM] = np.nan
G = A.shape[0]

# ================================================================== Fig. 1 descriptives with group-level uncertainty
fig, axs = plt.subplots(1, 3, figsize=(180 * MM, 60 * MM), gridspec_kw={'width_ratios': [1.25, 1, 1], 'wspace': 0.95})
ax = axs[0]; rows = []; ends = []
for c in range(7):
    gs = np.where(CI == c)[0]; Y = np.array([[np.nanmean(CH[g, t]) for t in range(15)] for g in gs])
    m = Y.mean(0); h = np.array([tci(Y[:, t])[1] for t in range(15)])
    ax.fill_between(range(1, 16), m - h, m + h, color=COL[c], alpha=0.07, lw=0)
    ax.plot(range(1, 16), m, color=COL[c], lw=1.1)
    ends.append([m[-1], c])
    for t in range(15): rows.append([LAB[c], t + 1, m[t], m[t] - h[t], m[t] + h[t], len(gs)])
ends.sort(); ys = [e[0] for e in ends]
for j in range(1, len(ys)):
    ys[j] = max(ys[j], ys[j - 1] + 0.05)
for (y0, c), y in zip(ends, ys):
    ax.text(15.4, y, LAB[c], color=COL[c], fontsize=6, va='center', clip_on=False)
pd.DataFrame(rows, columns=['regime', 'round', 'coop_group_mean', 'ci_lo', 'ci_hi', 'n_groups']).to_csv(f'{SD}/Fig1a.csv', index=False)
ax.set_xlim(1, 15); ax.set_ylim(0, 1); ax.set_xticks([1, 5, 10, 15]); ax.set_xlabel('Round'); ax.set_ylabel('Cooperation (group mean)')
ax.set_title('Final cooperation ranges from 0.13 to 0.78'); letter(ax, 'a', -0.2)
# payoff by action: one point per group, mean over rounds
ax = axs[1]; rows = []
for c in range(7):
    gs = np.where(CI == c)[0]; pc = []; pdf = []
    for g in gs:
        h = HUM[g]; a = CH[g]
        pc.append(np.nanmean(np.where(h & (a == 1), PAYREC[g], np.nan))); pdf.append(np.nanmean(np.where(h & (a == 0), PAYREC[g], np.nan)))
    for k, (vals, off, mk) in enumerate([(pc, -0.17, 'o'), (pdf, 0.17, 's')]):
        v = np.array(vals); jit = (np.random.default_rng(c * 10 + k).random(len(v)) - 0.5) * 0.12
        ax.scatter(c + off + jit, v, s=4, color=COL[c], alpha=0.45 if k == 0 else 0.45, marker=mk, lw=0, facecolor=COL[c] if k == 0 else 'none',
                   edgecolor=COL[c])
        mu, hh = tci(v); ax.errorbar(c + off, mu, yerr=hh, fmt=mk, ms=3.2, color=COL[c], mfc=COL[c] if k == 0 else 'white', mew=0.8, capsize=0, lw=0.8)
        for g, x in zip(gs, v): rows.append([LAB[c], ['cooperators', 'defectors'][k], int(D['GROUP'][g]), x])
pd.DataFrame(rows, columns=['regime', 'action', 'group', 'mean_payoff_per_round']).to_csv(f'{SD}/Fig1b.csv', index=False)
ax.set_xticks(range(7)); ax.set_xticklabels(LAB, rotation=40, ha='right'); ax.set_ylabel('Payoff per round')
ax.scatter([], [], marker='o', color='k', s=8, label='cooperators'); ax.scatter([], [], marker='s', facecolor='none', edgecolor='k', s=8, label='defectors')
ax.legend(frameon=False, loc='upper left', handletextpad=0.2)
ax.set_title('Defectors out-earn cooperators'); letter(ax, 'b', -0.22)
# regime-level association: share seen by prior defectors vs switching to cooperation; small points = groups
ax = axs[2]; rows = []
for c in range(7):
    gs = np.where(CI == c)[0]; xs = []; ys = []
    for g in gs:
        sh = []; yy = []
        for t in range(1, 15):
            for i in range(16):
                if HUM[g, t] [i] and CH[g, t - 1, i] == 0 and D['FEAS'][g, t, i]:
                    k = A[g, t, i].sum()
                    if k > 0: sh.append((A[g, t, i] * ACT[g, t - 1]).sum() / k); yy.append(CH[g, t, i])
        if len(yy) >= 5: xs.append(np.mean(sh)); ys.append(np.mean(yy)); rows.append([LAB[c], int(D['GROUP'][g]), xs[-1], ys[-1], len(yy)])
    ax.scatter(xs, ys, s=5, color=COL[c], alpha=0.4, lw=0)
    ax.scatter(np.mean(xs), np.mean(ys), s=22, color=COL[c], edgecolor='white', lw=0.6, zorder=3)
pd.DataFrame(rows, columns=['regime', 'group', 'share_seen_prior_defectors', 'p_coop_after_defect', 'n_decisions']).to_csv(f'{SD}/Fig1c.csv', index=False)
ax.set_xlabel('Cooperative share seen by prior defectors'); ax.set_ylabel('P(cooperate | defected before)')
ax.set_title('Regime-level association (ecological)'); letter(ax, 'c', -0.22); ax.margins(0.05)
fig.savefig(f'{FIG}/Fig1.pdf', bbox_inches='tight'); fig.savefig(f'{FIG}/Fig1.png', bbox_inches='tight', dpi=300); plt.close(fig)

# ================================================================== Fig. 2 simulator audit
CL = pd.read_csv(f'{TAB}/table_closed_loop.csv', keep_default_na=False, na_values=[''])
T2 = pd.read_csv(f'{TAB}/table2_fit_and_transfer.csv', keep_default_na=False, na_values=[''])
SL = {'null': 'Disposition only', 'selfish': 'Material payoff', 'ewa': 'EWA learning', 'imit': 'Payoff imitation', 'cc': 'Cond. coop. (share)',
      'fs': 'Inequity aversion', 'mcc': 'MCC', 'mcc_nl': 'MCC + unanimity', 'mcc_rl': 'MCC + reinforcement', 'mcc_imit': 'MCC + imitation',
      'mcc_ewa': 'MCC + EWA', 'pub_contemp': 'Published spec., same-round', 'bot_contemp': 'Pub. + trend, same-round', 'pub_lag': 'Published spec., lagged',
      'bot': 'Pub. + trend, lagged (ref.)', 'mcc_fs': 'MCC + scale', 'mcc_net': 'MCC + network feedback', 'full': 'Composite', 'lc2': 'Two types', 'lc3': 'Three types',
      'full-scale': 'Composite − scale', 'full-netfb': 'Composite − feedback', 'full-history': 'Composite − own history'}
fig = plt.figure(figsize=(180 * MM, 120 * MM)); gsp = fig.add_gridspec(2, 3, height_ratios=[1, 0.95], hspace=0.95, wspace=0.38, width_ratios=[1.25, 1, 1])
ax = fig.add_subplot(gsp[0, 0])
ladder = [('published', 'published', 'Published\nsimulator'), ('pub_contemp', None, 'Refit\nsame-\nround'), ('pub_lag', None, 'Refit\nlagged'),
          ('bot', None, '+trend\n+isol.'), ('full', None, 'Com-\nposite'), ('lc3', None, 'Three\ntypes')]
rows = []
for j, (m, tagfix, lab) in enumerate(ladder):
    for k, (tag, mk, col) in enumerate([('baseline_trained', 'o', '#1f5aa6'), ('loco', 's', '#e69f00')]):
        tg = tagfix or tag
        r = CL[(CL.model == m) & (CL.tag == tg) & (CL.variant == 'main')]
        if not len(r): continue
        r = r.iloc[0]; x = j + (k - 0.5) * 0.22 if tagfix is None else j
        if tagfix and k == 1: continue
        ax.errorbar(x, r.MAE, yerr=[[r.MAE - r.MAE_lo], [r.MAE_hi - r.MAE]], fmt=mk, ms=3.2, color=col if not tagfix else 'k', lw=0.8, capsize=0)
        rows.append([lab.replace('\n', ' '), tg, r.MAE, r.MAE_lo, r.MAE_hi])
pd.DataFrame(rows, columns=['step', 'training', 'MAE', 'lo', 'hi']).to_csv(f'{SD}/Fig2a.csv', index=False)
ax.set_xticks(range(len(ladder))); ax.set_xticklabels([l[2] for l in ladder], fontsize=5.5); ax.set_ylabel('Final-round MAE (7 regimes)')
ax.errorbar([], [], fmt='o', ms=3.2, color='#1f5aa6', label='trained on baseline'); ax.errorbar([], [], fmt='s', ms=3.2, color='#e69f00', label='regime held out')
ax.legend(frameon=False, loc='lower left', fontsize=5.5); ax.set_ylim(0, 0.24); ax.set_title('Specification steps vs closed-loop error')
letter(ax, 'a', -0.2)
ax = fig.add_subplot(gsp[0, 1:])
order = [m for m in ['null', 'selfish', 'ewa', 'imit', 'cc', 'fs', 'mcc', 'mcc_nl', 'mcc_rl', 'mcc_imit', 'mcc_ewa', 'pub_contemp', 'bot_contemp',
                     'pub_lag', 'mcc_fs', 'mcc_net', 'full', 'lc2', 'lc3'] if m in set(T2.model)]
LBL = {m: SL.get(m, m) for m in T2.model}; rows = []
for j, m in enumerate(order):
    r = T2[T2.model == m].iloc[0]
    for k, (g, s, col, mk) in enumerate([('loro_gain', 'loro_se', '#e69f00', 's'), ('b2n_gain', 'b2n_se', '#1f5aa6', 'o')]):
        if pd.notna(r.get(g)):
            ax.errorbar(j + (k - 0.5) * 0.25, r[g], yerr=1.96 * r[s], fmt=mk, ms=2.8, color=col, lw=0.7, capsize=0)
            rows.append([LBL[m], g, r[g], r[s]])
pd.DataFrame(rows, columns=['model', 'split', 'gain_x1e-2_nats_per_decision', 'se']).to_csv(f'{SD}/Fig2b.csv', index=False)
ax.axhline(0, color='k', lw=0.5, ls=':')
ax.set_xticks(range(len(order))); ax.set_xticklabels([LBL[m] for m in order], rotation=40, ha='right', fontsize=5.5)
ax.set_ylabel('Δ log score vs reference\n(10$^{-2}$ nats per decision)')
ax.set_symlog = None
lo = min(T2.loro_gain.min(), T2.b2n_gain.min()); ax.set_ylim(min(-6, lo - 0.6), max(1.6, np.nanmax([T2.loro_gain.max(), T2.b2n_gain.max()]) + 0.6))
ax.set_title('Held-out log score (orange: leave one regime out; blue: baseline → new)'); letter(ax, 'b', -0.11)
ax.text(0.99, 0.04, 'higher = better', transform=ax.transAxes, ha='right', fontsize=6, color='0.4')
ax = fig.add_subplot(gsp[1, :])
href = load('human_reference'); rows = []
Hm = [np.mean(np.array(href[c]['coop_groups'])[:, -1]) for c in CONDS]; Hh = [tci(np.array(href[c]['coop_groups'])[:, -1])[1] for c in CONDS]
ax.bar(range(7), Hm, width=0.7, color='0.88', edgecolor='0.6', lw=0.5, label='human groups (mean, 95% CI)', zorder=1)
ax.errorbar(range(7), Hm, yerr=Hh, fmt='none', ecolor='0.35', lw=0.8, zorder=2)
for c in CONDS:
    gq = np.array(href[c]['coop_groups'])[:, -1]
    ax.scatter(CONDS.index(c) + (np.random.default_rng(1).random(len(gq)) - 0.5) * 0.45, gq, s=3, color='0.55', zorder=2, lw=0)
for k, (m, tag, col, mk, lab) in enumerate([('published', 'published', '#b2182b', 'v', 'published simulator'), ('pub_lag', 'loco', '#9e7bb5', 'D', 'published spec., lagged'),
                                            ('full', 'loco', '#1f5aa6', 'o', 'composite'), ('lc3', 'loco', '#4daf4a', 's', 'three types')]):
    r = CL[(CL.model == m) & (CL.tag == tag) & (CL.variant == 'main')]
    if not len(r): continue
    v = [r.iloc[0][f'sim_{s}'] for s in SHORT]
    ax.scatter(np.arange(7) + (k - 1.5) * 0.15, v, marker=mk, s=12, color=col, zorder=4, label=lab, lw=0.3, edgecolor='white')
    for s, x in zip(LAB, v): rows.append([s, lab, tag, x])
for s, mm, hh in zip(LAB, Hm, Hh): rows.append([s, 'human', 'group mean', mm]); rows.append([s, 'human', 'ci_halfwidth', hh])
pd.DataFrame(rows, columns=['regime', 'series', 'training', 'final_coop']).to_csv(f'{SD}/Fig2c.csv', index=False)
ax.set_xticks(range(7)); ax.set_xticklabels([l + (' (surrogate)' if l == 'GraphNet' else '') for l in LAB]); ax.set_ylabel('Final-round cooperation')
ax.axhline(0, color='0.6', lw=0.5, zorder=0)
ax.set_ylim(-0.08, 1.18); ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0]); ax.legend(frameon=False, ncol=5, loc='upper left', columnspacing=1.0, handletextpad=0.2)
ax.set_title('Final-round cooperation: human groups vs closed-loop simulation (target regime held out)'); letter(ax, 'c', -0.045, 1.04)
fig.savefig(f'{FIG}/Fig2.pdf', bbox_inches='tight'); fig.savefig(f'{FIG}/Fig2.png', bbox_inches='tight', dpi=300); plt.close(fig)

# ================================================================== Fig. 3 within-model responses and neutralization
ff = {r['name']: r for r in load('fits_full') if 'vec' in r}
boot = [r for r in load('fits_boot') if r.get('name') == 'full' and 'vec' in r]
zq, wq = np.polynomial.hermite.hermgauss(40); zq = zq * np.sqrt(2); wq = wq / np.sqrt(np.pi)
F = M.build_features(M.load_panel(PANEL_PATH))
m1 = F['m1'] > 0
pbar = {a: float(F['paylag'][m1 & (F['alag'] == a)].mean()) for a in (0, 1)}
def curve(p, a, k, f):
    eta = p['b0'] + p['bt'] * 0.5 + p['ba'] * a + p['bf'] * f + p['baf'] * a * f + p['gC'] * f * k + p['gD'] * (1 - f) * k + p['bpi'] * pbar[a] * (2 * a - 1)
    s = np.exp(p['ls'])
    return (wq[None] / (1 + np.exp(-(eta[:, None] + s * zq[None])))).sum(1)
fig, axs = plt.subplots(1, 3, figsize=(180 * MM, 66 * MM), gridspec_kw={'wspace': 0.62, 'width_ratios': [1, 1.1, 1.0]})
ax = axs[0]; fgrid = np.linspace(0, 1, 41); pf = dict(zip(ff['full']['names'], ff['full']['vec'])); rows = []
for a, col in [(0, '#e69f00'), (1, '#1f5aa6')]:
    for k, ls in [(4, '-'), (12, '--')]:
        y = curve(pf, a, k, fgrid)
        B = np.array([curve(dict(zip(r['names'], r['vec'])), a, k, fgrid) for r in boot]) if boot else None
        if B is not None and len(B) > 5:
            lo, hi = np.percentile(B, [2.5, 97.5], 0); ax.fill_between(fgrid, lo, hi, color=col, alpha=0.15, lw=0)
        else: lo = hi = np.full_like(y, np.nan)
        # empirical support: share range observed for this prior action and degree band
        kb = (F['k'] >= k - 2) & (F['k'] <= k + 2) & m1 & (F['alag'] == a)
        q = np.percentile(F['f'][kb], [5, 95]) if kb.sum() > 20 else (0, 1)
        sel = (fgrid >= q[0]) & (fgrid <= q[1])
        ax.plot(fgrid, y, ls=ls, color=col, lw=0.6, alpha=0.5); ax.plot(fgrid[sel], y[sel], ls=ls, color=col, lw=1.3)
        for x_, y_, l_, h_ in zip(fgrid, y, lo, hi): rows.append([a, k, x_, y_, l_, h_, bool(q[0] <= x_ <= q[1])])
pd.DataFrame(rows, columns=['prev_action_C', 'degree', 'share', 'p_coop', 'boot_lo', 'boot_hi', 'within_5_95pct_support']).to_csv(f'{SD}/Fig3a.csv', index=False)
for lab, col, ls in [('prev. defected, k=4', '#e69f00', '-'), ('prev. defected, k=12', '#e69f00', '--'), ('prev. cooperated, k=4', '#1f5aa6', '-'),
                     ('prev. cooperated, k=12', '#1f5aa6', '--')]:
    ax.plot([], [], color=col, ls=ls, label=lab)
ax.legend(frameon=False, loc='upper left', fontsize=5.5, handlelength=1.8)
ax.set_xlabel('Cooperative share of neighbours (previous round)'); ax.set_ylabel('Predicted P(cooperate), population average')
ax.set_ylim(0, 1); ax.set_title('Within-model response surface'); letter(ax, 'a', -0.2)
ax = axs[1]; rows = []
KO = NUM.get('ko', {}); KB = NUM.get('ko_boot', {}); HG = NUM.get('human_gaps', {})
contr = [('graphnet_static', 'GraphNet\n(surrogate)\n− static'), ('encouragement_static', 'Encourage-\nment (exact)\n− static'), ('static_maxconn', 'Static\n− max.\nconn.')]
for j, (g, lab) in enumerate(contr):
    base = KO.get(f'ko_prob|{g}|none', {}).get('sim_gap', np.nan)
    ax.bar(j - 0.27, base, width=0.25, color='0.6', label='composite model' if j == 0 else None)
    for k, (ch, col, nm) in enumerate([('cc', '#1f5aa6', 'share channel removed'), ('scale', '#e69f00', 'scale channel removed')]):
        v = KO.get(f'ko_prob|{g}|{ch}', {}).get('sim_gap', np.nan)
        ax.bar(j + k * 0.27, v, width=0.25, color=col, label=nm if j == 0 else None)
        rows.append([lab.replace('\n', ' '), ch, base, v, KB.get(f'{g}|{ch}', {}).get('lo'), KB.get(f'{g}|{ch}', {}).get('hi')])
    ax.plot([j - 0.42, j + 0.42], [HG.get(g, np.nan)] * 2, color='k', lw=0.9, ls=(0, (2, 1)))
ax.plot([], [], color='k', lw=0.9, ls=(0, (2, 1)), label='human gap')
pd.DataFrame(rows, columns=['contrast', 'channel', 'sim_gap_full_model', 'sim_gap_after_removal', 'share_removed_boot_lo', 'share_removed_boot_hi']).to_csv(f'{SD}/Fig3b.csv', index=False)
ax.axhline(0, color='k', lw=0.5); ax.set_xticks(range(3)); ax.set_xticklabels([c[1] for c in contr], fontsize=5.5)
ax.set_ylabel('Final-round gap'); ax.set_ylim(-0.02, 0.56); ax.legend(frameon=False, fontsize=5.5, loc='upper left', ncol=1)
ax.set_title('Probability-preserving channel removal'); letter(ax, 'b', -0.2)
ax = axs[2]; SH = NUM.get('shapley', {}); rows = []
chs = [('cc', 'share (conditional coop.)', '#1f5aa6'), ('scale', 'scale (counts)', '#e69f00'), ('netfb', 'network feedback', '#4daf4a'),
       ('rl', 'payoff reinforcement', '#9e7bb5'), ('persist', 'own-lag', '#7f7f7f')]
for j, (g, lab) in enumerate(contr):
    if g not in SH: continue
    pos = 0; neg = 0
    for ch, nm, col in chs:
        v = SH[g]['shapley_gap_reduction'][ch]
        ax.barh(j, v, left=pos if v >= 0 else neg, color=col, height=0.55, label=nm if j == 0 else None)
        if v >= 0: pos += v
        else: neg += v
        rows.append([lab.replace('\n', ' '), nm, v, SH[g]['base_gap']])
    ax.plot([SH[g]['base_gap']] * 2, [j - 0.35, j + 0.35], color='k', lw=0.8)
pd.DataFrame(rows, columns=['contrast', 'channel', 'shapley_gap_reduction', 'simulated_gap']).to_csv(f'{SD}/Fig3c.csv', index=False)
ax.set_yticks(range(3)); ax.set_yticklabels(['GraphNet\n− static', 'Encour.\n− static', 'Static −\nmax. conn.'], fontsize=5.5); ax.invert_yaxis(); ax.axvline(0, color='k', lw=0.5)
ax.set_xlabel('Shapley contribution to simulated gap\n(black tick = simulated gap)'); ax.legend(frameon=False, fontsize=5.2, loc='upper center', bbox_to_anchor=(0.4, -0.26), ncol=2)
ax.set_title('Decomposition over five channels'); letter(ax, 'c', -0.38)
fig.savefig(f'{FIG}/Fig3.pdf', bbox_inches='tight'); fig.savefig(f'{FIG}/Fig3.png', bbox_inches='tight', dpi=300); plt.close(fig)

# ================================================================== Fig. 4 invariance and latent types
INV = pd.read_csv(f'{TAB}/table_invariance.csv', keep_default_na=False, na_values=[''])
fig, axs = plt.subplots(1, 3, figsize=(180 * MM, 66 * MM), gridspec_kw={'wspace': 0.85, 'width_ratios': [1.2, 0.85, 1.05]})
ax = axs[0]; rows = []
inv = INV.dropna(subset=['LR_levels']).copy(); inv['ord'] = inv.LR / inv.df_effective; inv = inv.sort_values('ord')
LB = {m: SL.get(m, m) for m in T2.model}
for j, r in enumerate(inv.itertuples()):
    parts = [(r.LR_levels, '0.65', 'levels'), (r.LR_heterogeneity_isolation, '#9e7bb5', 'heterogeneity, isolation'), (r.LR_motive_slopes, '#1f5aa6', 'motive slopes')]
    left = 0
    for v, col, nm in parts:
        ax.barh(j, v / r.df_effective, left=left, color=col, height=0.6, label=nm if j == 0 else None); left += v / r.df_effective
    if pd.notna(getattr(r, 'null_LR_mean', np.nan)):
        ax.plot([r.null_LR_mean / r.df_effective] * 2, [j - 0.35, j + 0.35], color='k', lw=0.9)
    rows.append([LB.get(r.model, r.model), r.LR, r.df_nominal, r.df_effective, r.LR_levels, r.LR_heterogeneity_isolation, r.LR_motive_slopes,
                 getattr(r, 'null_LR_mean', np.nan), getattr(r, 'p_boot', np.nan)])
ax.plot([], [], color='k', lw=0.9, label='parametric-bootstrap null mean')
pd.DataFrame(rows, columns=['model', 'LR', 'df_nominal', 'df_effective', 'LR_levels', 'LR_het_iso', 'LR_motive', 'null_LR_mean', 'p_boot']).to_csv(f'{SD}/Fig4a.csv', index=False)
ax.set_yticks(range(len(inv))); ax.set_yticklabels([LB.get(m, m) for m in inv.model], fontsize=5.5)
ax.set_xlabel('LR per effective degree of freedom'); ax.legend(frameon=False, fontsize=5.2, loc='upper center', bbox_to_anchor=(0.35, -0.2), ncol=2)
ax.set_title('Invariance LR by parameter block'); letter(ax, 'a', -0.62)
ax = axs[1]; rows = []
inv2 = INV.dropna(subset=['pred_discrepancy_mean']).sort_values('pred_discrepancy_mean')
ax.barh(range(len(inv2)), inv2.pred_discrepancy_mean, color='#1f5aa6', height=0.6)
for j, r in enumerate(inv2.itertuples()): rows.append([LB.get(r.model, r.model), r.pred_discrepancy_mean])
pd.DataFrame(rows, columns=['model', 'mean_abs_prob_difference_regime_vs_pooled']).to_csv(f'{SD}/Fig4b.csv', index=False)
ax.set_yticks(range(len(inv2))); ax.set_yticklabels([LB.get(m, m) for m in inv2.model], fontsize=5.5)
ax.set_xlabel('Mean |P(regime-specific) − P(pooled)|'); ax.set_title('Practical size of instability'); letter(ax, 'b', -0.75)
ax = axs[2]; rows = []
lc = NUM.get('lc3', {}).get('classes', [])
if lc:
    pl = dict(zip(M.param_names('lc|mcc_fs', 3), ff['lc3']['vec']))
    states = [('D, all-D, k=4', 0, 0.0, 4), ('D, all-C, k=4', 0, 1.0, 4), ('D, all-C, k=12', 0, 1.0, 12), ('C, all-C, k=4', 1, 1.0, 4), ('C, all-C, k=12', 1, 1.0, 12), ('C, half-C, k=8', 1, 0.5, 8)]
    lg = np.r_[0.0, [pl[f'w_{c}'] for c in (1, 2)]]; w = np.exp(lg - lg.max()); w /= w.sum(); oc = np.argsort(-w)
    cols = ['#1f5aa6', '#e69f00', '#4daf4a']
    for j, c in enumerate(oc):
        ys = []
        for nm, a, f, k in states:
            eta = pl[f'b0_{c}'] + pl['bt'] * 0.5 + pl[f'ba_{c}'] * a + pl[f'bf_{c}'] * f + pl[f'baf_{c}'] * a * f + pl[f'gC_{c}'] * f * k + pl[f'gD_{c}'] * (1 - f) * k
            ys.append(1 / (1 + np.exp(-eta))); rows.append([j + 1, w[c], nm, ys[-1]])
        cl = lc[j]
        lab = f"type {j + 1}: {100 * cl['weight']:.0f}%" + (f" [{100 * cl['weight_lo']:.0f}, {100 * cl['weight_hi']:.0f}]" if 'weight_lo' in cl else '')
        ax.plot(range(len(states)), ys, marker='o', ms=3, color=cols[j], label=lab)
    ax.set_xticks(range(len(states))); ax.set_xticklabels([s[0] for s in states], rotation=40, ha='right', fontsize=5.5)
    ax.set_ylim(-0.02, 1.02); ax.set_ylabel('P(cooperate), mid-game'); ax.legend(frameon=False, fontsize=5.5, loc='upper center', bbox_to_anchor=(0.45, -0.36), ncol=2)
pd.DataFrame(rows, columns=['type', 'weight', 'state', 'p_coop']).to_csv(f'{SD}/Fig4c.csv', index=False)
ax.set_title('Latent response types (descriptive)'); letter(ax, 'c', -0.22)
fig.savefig(f'{FIG}/Fig4.pdf', bbox_inches='tight'); fig.savefig(f'{FIG}/Fig4.png', bbox_inches='tight', dpi=300); plt.close(fig)

# ================================================================== Extended Data Fig. 1 recovery (AIC and BIC)
fig, axs = plt.subplots(1, 2, figsize=(180 * MM, 78 * MM), gridspec_kw={'wspace': 0.55})
for ax, crit, L in zip(axs, ['AIC', 'BIC'], ['a', 'b']):
    p = f'{TAB}/table_recovery_{crit}.csv'
    if not os.path.exists(p): continue
    Mx = pd.read_csv(p, index_col=0, keep_default_na=False, na_values=['']); Mx.to_csv(f'{SD}/EDFig1{L}.csv')
    cm = LinearSegmentedColormap.from_list('b', ['#ffffff', '#1f5aa6'])
    ax.imshow(Mx.values, cmap=cm, vmin=0, vmax=Mx.values.max())
    for i in range(Mx.shape[0]):
        for j in range(Mx.shape[1]):
            v = Mx.values[i, j]
            if v: ax.text(j, i, str(v), ha='center', va='center', fontsize=5.5, color='white' if v > 12 else 'k')
    ax.set_xticks(range(Mx.shape[1])); ax.set_xticklabels([LB.get(m, m) for m in Mx.columns], rotation=55, ha='right', fontsize=5)
    ax.set_yticks(range(Mx.shape[0])); ax.set_yticklabels([LB.get(m, m) for m in Mx.index], fontsize=5)
    ax.set_xlabel(f'Selected by {crit}'); ax.set_ylabel('Generating model'); ax.set_title(f'Model recovery ({crit})'); letter(ax, L, -0.55)
fig.savefig(f'{FIG}/ExtendedDataFig1.pdf', bbox_inches='tight'); fig.savefig(f'{FIG}/ExtendedDataFig1.png', bbox_inches='tight', dpi=300); plt.close(fig)

# ================================================================== Extended Data Fig. 2 network and trajectory calibration
NC = json.load(open(f'{TAB}/network_calibration.json')) if os.path.exists(f'{TAB}/network_calibration.json') else {}
fig, axs = plt.subplots(2, 7, figsize=(180 * MM, 62 * MM), sharex=True, gridspec_kw={'wspace': 0.12, 'hspace': 0.35}); rows = []
for ci, s in enumerate(SHORT):
    for row, key_h, key_s, yl in [(0, 'coop_hum', 'coop_sim', 'Cooperation'), (1, 'density_hum', 'density_sim', 'Tie density')]:
        ax = axs[row, ci]
        for tagk, col, ls, nm in [('full|loco', '#1f5aa6', '-', 'composite (held out)'), ('published|published', '#b2182b', '--', 'published simulator')]:
            d = NC.get(tagk, {}).get(s)
            if not d: continue
            ax.plot(range(1, 16), d[key_s], color=col, ls=ls, lw=0.9, label=nm if (ci == 0 and row == 0) else None)
            for t, v in enumerate(d[key_s]): rows.append([LAB[ci], yl, nm, t + 1, v])
        d = NC.get('full|loco', {}).get(s)
        if d:
            ax.plot(range(1, 16), d[key_h], color='k', lw=1.1, label='human' if (ci == 0 and row == 0) else None)
            for t, v in enumerate(d[key_h]): rows.append([LAB[ci], yl, 'human', t + 1, v])
        ax.set_ylim(0, 1)
        if ci: ax.set_yticklabels([])
        else: ax.set_ylabel(yl)
        if row == 0: ax.set_title(LAB[ci] + (' (surr.)' if s == 'graphnet' else ''), fontsize=6)
        if row == 1: ax.set_xticks([1, 8, 15])
h_, l_ = axs[0, 0].get_legend_handles_labels(); fig.legend(h_, l_, frameon=False, fontsize=6, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.1))
pd.DataFrame(rows, columns=['regime', 'quantity', 'series', 'round', 'value']).to_csv(f'{SD}/EDFig2.csv', index=False)
fig.supxlabel('Round', fontsize=7, y=0.0)
fig.savefig(f'{FIG}/ExtendedDataFig2.pdf', bbox_inches='tight'); fig.savefig(f'{FIG}/ExtendedDataFig2.png', bbox_inches='tight', dpi=300); plt.close(fig)

# ================================================================== Extended Data Fig. 3 state support of prior defectors
SUP = json.load(open(f'{TAB}/state_support_prev_defectors.json'))
fig, axs = plt.subplots(1, 7, figsize=(180 * MM, 34 * MM), gridspec_kw={'wspace': 0.12}); rows = []
for ci, s in enumerate(SHORT):
    ax = axs[ci]; Tt = np.array(SUP[s]); P_ = Tt / max(Tt.sum(), 1)
    ax.imshow(P_[1:], cmap=LinearSegmentedColormap.from_list('b', ['#ffffff', '#1f5aa6']), vmin=0, vmax=0.25, origin='lower', aspect='auto')
    for i in range(1, 5):
        for j in range(5):
            if Tt[i, j]: ax.text(j, i - 1, str(Tt[i, j]), ha='center', va='center', fontsize=4.2, color='white' if P_[i, j] >= 0.20 else 'k')
            rows.append([LAB[ci], ['1-3', '4-7', '8-11', '12-15'][i - 1], ['<.25', '.25-.5', '.5-.75', '.75-<1', '1'][j], Tt[i, j]])
    ax.set_xticks(range(5)); ax.set_xticklabels(['<.25', '<.5', '<.75', '<1', '1'], fontsize=4.5)
    ax.set_yticks(range(4)); ax.set_yticklabels(['1–3', '4–7', '8–11', '12–15'] if ci == 0 else [], fontsize=5)
    ax.set_title(LAB[ci], fontsize=6)
axs[0].set_ylabel('Degree k'); fig.supxlabel('Cooperative share seen (prior defectors)', fontsize=7, y=-0.12)
pd.DataFrame(rows, columns=['regime', 'degree_bin', 'share_bin', 'n_decisions']).to_csv(f'{SD}/EDFig3.csv', index=False)
fig.savefig(f'{FIG}/ExtendedDataFig3.pdf', bbox_inches='tight'); fig.savefig(f'{FIG}/ExtendedDataFig3.png', bbox_inches='tight', dpi=300); plt.close(fig)

# ================================================================== Extended Data Fig. 4 closed-loop sensitivity
fig, ax = plt.subplots(figsize=(120 * MM, 55 * MM)); rows = []
variants = [('main', 'main'), ('no_dropout', 'no dropout'), ('no_capital', 'no capital rule'), ('acc_empirical', 'oracle acceptance'),
            ('log_surrogates', 'log surrogates'), ('graphnet_logit', 'richer GraphNet surr.')]
mods = [('published', 'published', '#b2182b', 'published simulator'), ('pub_lag', 'loco', '#9e7bb5', 'published spec., lagged'), ('bot', 'loco', '#7f7f7f', '+ trend, isolation'),
        ('full', 'loco', '#1f5aa6', 'composite'), ('lc3', 'loco', '#4daf4a', 'three types')]
for j, (mm, tag, col, nm) in enumerate(mods):
    for k, (v, vl) in enumerate(variants):
        r = CL[(CL.model == mm) & (CL.tag == tag) & (CL.variant == v)]
        if v == 'graphnet_logit':   # only GraphNet changes: combine with main for the other regimes
            rm = CL[(CL.model == mm) & (CL.tag == tag) & (CL.variant == 'main')]
            continue
        if len(r):
            ax.scatter(k + (j - 2) * 0.12, r.iloc[0].MAE, color=col, s=10, label=nm if k == 0 else None, zorder=3)
            rows.append([nm, vl, r.iloc[0].MAE])
pd.DataFrame(rows, columns=['model', 'variant', 'MAE']).to_csv(f'{SD}/EDFig4.csv', index=False)
ax.set_xticks(range(len(variants) - 1)); ax.set_xticklabels([v[1] for v in variants[:-1]], fontsize=6)
ax.set_ylabel('Final-round MAE'); ax.set_ylim(bottom=0); ax.legend(frameon=False, fontsize=5.5, ncol=2)
ax.set_title('Composite lowest and published simulator highest error under every variant')
fig.savefig(f'{FIG}/ExtendedDataFig4.pdf', bbox_inches='tight'); fig.savefig(f'{FIG}/ExtendedDataFig4.png', bbox_inches='tight', dpi=300); plt.close(fig)
print('figures written to', FIG)
