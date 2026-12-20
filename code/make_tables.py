"""Aggregate results/*.json into tables/*.csv and tables/paper_numbers.json (every number quoted in the paper).

Usage: python code/make_tables.py [results_dir] [tables_dir] [panel_path]
"""
import os, sys, json, itertools
import numpy as np, pandas as pd, torch
import models as M

RES = sys.argv[1] if len(sys.argv) > 1 else 'results'
TAB = sys.argv[2] if len(sys.argv) > 2 else 'tables'
os.makedirs(TAB, exist_ok=True)
CONDS = M.COND_ORDER
SHORT = ['static', 'random', 'clustering', 'graphnet', 'encouragement', 'neutral', 'maxconn']
NUM = {}
rng = np.random.default_rng(11)


def load(n):
    p = f'{RES}/{n}.json'
    return json.load(open(p))['results'] if os.path.exists(p) else None


PANEL_PATH = sys.argv[3] if len(sys.argv) > 3 else None
PANEL = M.load_panel(PANEL_PATH); F = M.build_features(PANEL)
GRP = F['group']; COND = F['cond']; NDEC = int(F['m'].sum()); NPART = F['y'].shape[0]
NUM['n_decisions_modelled'] = NDEC; NUM['n_participants'] = NPART
NUM['n_decisions_round2plus'] = int(F['m1'].sum())
LABEL = {'null': 'Disposition only', 'selfish': 'Material payoff (degree)', 'cc': 'Conditional cooperation (share)',
         'fs': 'Inequity aversion (counts)', 'bot': 'Published form, refit (lagged)', 'bot_contemp': 'Published form + trend, same-round inputs',
         'pub_lag': 'Published specification, lagged inputs', 'pub_contemp': 'Published specification, same-round inputs',
         'mcc': 'Moody conditional cooperation (MCC)', 'mcc_fs': 'MCC + scale', 'mcc_net': 'MCC + network feedback',
         'mcc_rl': 'MCC + payoff reinforcement', 'mcc_nl': 'MCC + unanimity threshold', 'imit': 'Payoff-biased imitation',
         'mcc_imit': 'MCC + payoff-biased imitation', 'ewa': 'EWA payoff learning', 'mcc_ewa': 'MCC + EWA', 'full': 'Composite (full)',
         'full-scale': 'Composite without scale', 'full-netfb': 'Composite without network feedback', 'full-rl': 'Composite without reinforcement',
         'full-int': 'Composite without share x own-lag', 'full-persist': 'Composite without own-lag main effect',
         'full-history': 'Composite without any own-history term', 'lc2': 'Two latent response types', 'lc3': 'Three latent response types'}

# ------------------------------------------------------------------ reconstruction audit
au = json.load(open(f'{RES}/reconstruction_audit.json')) if os.path.exists(f'{RES}/reconstruction_audit.json') else {}
for k in ['n_groups', 'n_participants', 'n_human_decisions', 'action_match_choice_vs_edgelog', 'n_action_mismatch', 'payoff_match',
          'n_payoff_mismatch', 'capital_accounting_match', 'n_infeasible_human', 'n_infeasible_human_choosing_C', 'n_boundary_human',
          'acceptance_inference_agreement', 'acceptance_records', 'bot_node_rounds', 'participants_ever_replaced', 'dec_records_human_decider']:
    if k in au: NUM['recon_' + k] = au[k]
if au: NUM['recon_infeasible_by_condition'] = au['infeasible_by_condition']; NUM['recon_anomaly_groups'] = au['payoff_anomaly_groups']

# ------------------------------------------------------------------ replication
rep = load('replication')
if rep:
    rows = []
    for nm in ['released_columns', 'reconstructed_contemporaneous', 'reconstructed_lagged']:
        r = rep[nm]
        rows.append([nm, *np.round(r['coef'], 3), *np.round(r['se'], 3), *np.round(r['coef_raw'], 3), round(r['sd_re'], 3), round(r['nll'], 2)])
    pd.DataFrame(rows, columns=['inputs', 'b0', 'b_k', 'b_nC', 'b_f', 'se0', 'se_k', 'se_nC', 'se_f', 'raw_b0', 'raw_k', 'raw_nC', 'raw_f',
                                'sd_re', 'nll']).to_csv(f'{TAB}/table1_glmm_replication.csv', index=False)
    NUM['glmm'] = {nm: {'coef': rep[nm]['coef'], 'coef_raw': rep[nm]['coef_raw'], 'nll': rep[nm]['nll']} for nm in
                   ['released_columns', 'reconstructed_contemporaneous', 'reconstructed_lagged']}
    NUM['glmm_n'] = rep['n']; NUM['glmm_contrasts'] = rep['contrasts']; NUM['glmm_column_agreement'] = rep['column_agreement']

# ------------------------------------------------------------------ quadrature
qd = load('quadrature')
if qd:
    rows = []
    for x in qd:
        f = x['fixed_at_agh40']
        rows.append({'model': x['name'], **{k: round(v, 3) for k, v in f.items()}, 'grad_max_agh40': x['grad_max_agh40'],
                     'gh30_estimate_nll_gh30': x['gh30_estimate']['nll_gh30'], 'gh30_estimate_nll_accurate': x['gh30_estimate']['nll_accurate'],
                     'gh30_estimate_grad_accurate': x['gh30_estimate']['grad_max_accurate'], 'nll_agh80_refit': x['nll_agh80_refit'],
                     'max_abs_param_diff_agh40_vs_agh80': float(np.max(np.abs(np.array(x['vec_agh40']) - np.array(x['vec_agh80'])))),
                     'max_abs_param_diff_gh30_vs_agh40': float(np.max(np.abs(np.array(x['vec_agh40']) - np.array(x['vec_gh30']))))})
    qdf = pd.DataFrame(rows); qdf.to_csv(f'{TAB}/table_quadrature.csv', index=False)
    NUM['quad'] = qdf.set_index('model').to_dict('index')

# ------------------------------------------------------------------ fits, information criteria
ff = {r['name']: r for r in load('fits_full') or [] if 'vec' in r}
loco = [r for r in load('fits_loco') or [] if 'vec' in r]
order = [m for m in LABEL if m in ff]


def score_table(loco):
    """Prequential log score per decision for every model and fold; paired gains vs 'bot' with group-cluster SEs."""
    m = F['m']; y = F['y']
    out = {}
    for r in loco:
        idx = np.array(r['test_idx']); pq = np.clip(np.array(r['test_preq']), 1e-12, 1 - 1e-12)
        ls = y[idx] * np.log(pq) + (1 - y[idx]) * np.log(1 - pq)
        out[(r['name'], r['tag'])] = (idx, ls, pq)
    return out


ST = score_table(loco)


def paired(a, b, fold, rounds=(1, 15)):
    """Mean per-decision log-score gain of model a over b in fold; SE clustered by group."""
    ia, la, _ = ST[(a, fold)]; ib, lb, _ = ST[(b, fold)]
    assert (ia == ib).all()
    mm = F['m'][ia].copy(); mm[:, :rounds[0]] = 0; mm[:, rounds[1]:] = 0
    d = ((la - lb) * mm).sum(1); n = mm.sum(1); g = GRP[ia]
    gain = d.sum() / n.sum()
    gs = np.unique(g); sg = np.array([d[g == x].sum() - gain * n[g == x].sum() for x in gs])
    se = np.sqrt(len(gs) / (len(gs) - 1) * (sg ** 2).sum()) / n.sum()
    return float(gain), float(se), int(n.sum())


def pooled_loro(a, b, rounds=(0, 15)):
    """Leave-one-regime-out: concatenate the seven held-out folds."""
    D = []; Nn = []; Gg = []
    for c in CONDS:
        if (a, c) not in ST or (b, c) not in ST: return (np.nan, np.nan, 0)
        ia, la, _ = ST[(a, c)]; ib, lb, _ = ST[(b, c)]
        mm = F['m'][ia].copy(); mm[:, :rounds[0]] = 0; mm[:, rounds[1]:] = 0
        D.append(((la - lb) * mm).sum(1)); Nn.append(mm.sum(1)); Gg.append(GRP[ia])
    d = np.concatenate(D); n = np.concatenate(Nn); g = np.concatenate(Gg); gain = d.sum() / n.sum()
    gs = np.unique(g); sg = np.array([d[g == x].sum() - gain * n[g == x].sum() for x in gs])
    return float(gain), float(np.sqrt(len(gs) / (len(gs) - 1) * (sg ** 2).sum()) / n.sum()), int(n.sum())


def brier_auc(a, rounds=(1, 15)):
    ys = []; ps = []
    for c in CONDS:
        if (a, c) not in ST: return np.nan, np.nan
        ia, _, pq = ST[(a, c)]; mm = F['m'][ia].copy().astype(bool); mm[:, :rounds[0]] = False
        ys.append(F['y'][ia][mm]); ps.append(pq[mm])
    y = np.concatenate(ys); p = np.concatenate(ps)
    from scipy.stats import rankdata
    rk = rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    auc = (rk[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return float(np.mean((p - y) ** 2)), float(auc)


rows = []
for m in order:
    r = ff[m]; k = len(r['vec']); nll = r['nll']
    row = {'model': m, 'label': LABEL[m], 'k': k, 'nll': nll, 'AIC': 2 * nll + 2 * k, 'BIC_decisions': 2 * nll + k * np.log(NDEC),
           'BIC_participants': 2 * nll + k * np.log(NPART), 'grad_max': r['grad_max']}
    if m != 'bot' and ('bot', CONDS[0]) in ST and (m, CONDS[0]) in ST:
        row['loro_gain'], row['loro_se'], _ = pooled_loro(m, 'bot')
        row['loro_gain_r2_15'], row['loro_se_r2_15'], _ = pooled_loro(m, 'bot', (1, 15))
        row['b2n_gain'], row['b2n_se'], _ = paired(m, 'bot', 'BASELINE->NEW', (0, 15))
    if (m, CONDS[0]) in ST:
        row['brier_r2_15'], row['auc_r2_15'] = brier_auc(m)
        row['brier_all'], row['auc_all'] = brier_auc(m, (0, 15))
    rows.append(row)
T2 = pd.DataFrame(rows)
for c in ['loro_gain', 'loro_se', 'loro_gain_r2_15', 'loro_se_r2_15', 'b2n_gain', 'b2n_se']:
    if c in T2: T2[c] = T2[c] * 100     # x10^-2 nats per decision
T2.to_csv(f'{TAB}/table2_fit_and_transfer.csv', index=False)
NUM['models'] = T2.set_index('model').to_dict('index')
NUM['aic_best'] = T2.sort_values('AIC').model.tolist()[:5]
NUM['bic_best'] = T2.sort_values('BIC_decisions').model.tolist()[:5]
if 'loro_gain' in T2: NUM['loro_best'] = T2.sort_values('loro_gain', ascending=False).model.tolist()[:5]

# per-regime LORO gains, Holm adjusted, for key models
from scipy.stats import norm
rows = []
for m in [x for x in ['full', 'lc3', 'lc2', 'mcc_fs', 'mcc_ewa', 'mcc_imit', 'ewa', 'selfish', 'pub_lag'] if x in ff]:
    ps = []; rr = []
    for c in CONDS:
        if (m, c) in ST and ('bot', c) in ST:
            g_, s_, n_ = paired(m, 'bot', c, (0, 15)); z = g_ / s_; p = 2 * norm.sf(abs(z)); rr.append([m, c, g_ * 100, s_ * 100, n_, p]); ps.append(p)
    if rr:
        o = np.argsort(ps); adj = np.empty(len(ps)); run = 0
        for j, ix in enumerate(o):
            run = max(run, min(1, (len(ps) - j) * ps[ix])); adj[ix] = run
        for j, x in enumerate(rr): rows.append(x + [adj[j]])
PR = pd.DataFrame(rows, columns=['model', 'held_out_regime', 'gain_x100', 'se_x100', 'n_dec', 'p', 'p_holm'])
PR.to_csv(f'{TAB}/table_loro_by_regime.csv', index=False)
NUM['loro_by_regime'] = {m: PR[PR.model == m].set_index('held_out_regime')[['gain_x100', 'se_x100', 'p_holm']].to_dict('index') for m in PR.model.unique()}
# direct paired comparisons
pc = {}
for a, b in [('lc3', 'full'), ('lc3', 'lc2'), ('full', 'mcc_fs'), ('mcc_ewa', 'mcc'), ('mcc_imit', 'mcc'), ('full', 'mcc_ewa'), ('bot', 'pub_lag'),
             ('pub_lag', 'pub_contemp'), ('full', 'full-scale'), ('full', 'full-netfb'), ('full', 'full-rl'), ('full', 'full-int'),
             ('full', 'full-persist'), ('full', 'full-history'), ('mcc_fs', 'mcc'), ('fs', 'cc'), ('mcc', 'cc')]:
    if (a, CONDS[0]) in ST and (b, CONDS[0]) in ST:
        g_, s_, _ = pooled_loro(a, b); g2, s2, _ = paired(a, b, 'BASELINE->NEW', (0, 15))
        pc[f'{a}_vs_{b}'] = {'loro': g_ * 100, 'loro_se': s_ * 100, 'b2n': g2 * 100, 'b2n_se': s2 * 100}
NUM['paired'] = pc
pd.DataFrame(pc).T.to_csv(f'{TAB}/table_paired_comparisons.csv')

# ------------------------------------------------------------------ parameters with bootstrap intervals
boot = [r for r in load('fits_boot') or [] if 'vec' in r]
def boot_ci(name):
    V = np.array([r['vec'] for r in boot if r['name'] == name])
    return (np.percentile(V, 2.5, 0), np.percentile(V, 97.5, 0), V) if len(V) else (None, None, np.zeros((0,)))
par_rows = []
for m in [x for x in ['full', 'mcc_fs', 'bot', 'pub_lag', 'pub_contemp', 'mcc_ewa', 'ewa', 'mcc_imit', 'imit'] if x in ff]:
    r = ff[m]; lo, hi, V = boot_ci(m)
    for j, n in enumerate(r['names']):
        par_rows.append({'model': m, 'param': n, 'est': r['vec'][j], 'se_hessian': r.get('se', [np.nan] * len(r['vec']))[j],
                         'boot_lo': lo[j] if lo is not None else np.nan, 'boot_hi': hi[j] if hi is not None else np.nan, 'n_boot': len(V)})
P3 = pd.DataFrame(par_rows); P3.to_csv(f'{TAB}/table3_parameters.csv', index=False)
NUM['params'] = {m: P3[P3.model == m].set_index('param')[['est', 'se_hessian', 'boot_lo', 'boot_hi']].to_dict('index') for m in P3.model.unique()}
for m in ['ewa', 'mcc_ewa']:
    if m in ff:
        p = dict(zip(ff[m]['names'], ff[m]['vec']))
        NUM[f'{m}_natural'] = {'phi': 1 / (1 + np.exp(-p['phi_u'])), 'delta': 1 / (1 + np.exp(-p['delta_u'])), 'lambda': p['lam']}

# derived effects of the composite model (point and bootstrap)
def derived(p):
    o = {}
    for k in (4, 8, 12):
        for a in (0, 1):
            o[f'dlogit_df_k{k}_a{a}'] = p['bf'] + p['baf'] * a + (p['gC'] - p['gD']) * k
    for f in (0.0, 0.5, 1.0):
        o[f'dlogit_dk_f{f}'] = p['gC'] * f + p['gD'] * (1 - f)
    pbar = float(F['paylag'][F['m1'] > 0].mean())
    for f in (0.0, 0.25, 0.5, 0.75, 1.0):
        o[f'own_lag_effect_f{f}'] = p['ba'] + p['baf'] * f + 2 * p['bpi'] * pbar   # dnC = 0
    o['own_lag_effect_pbar'] = pbar
    r_ = p['gC'] / (-p['gD']) if p['gD'] != 0 else np.nan
    o['fs_ratio_r'] = r_
    o['fs_beta_at_alpha0'] = 1 / 3 + r_ / 3; o['fs_beta_at_alpha1'] = 1 / 3 + r_ * (4 / 3)
    o['netfb_equiv_paylag_coef'] = -p['r0'] / 0.1 - p['bpi']    # rho0*dnC - bpi*paylag rewritten for prior defectors
    return o
if 'full' in ff:
    pf = dict(zip(ff['full']['names'], ff['full']['vec'])); dp = derived(pf)
    Vb = [derived(dict(zip(r['names'], r['vec']))) for r in boot if r['name'] == 'full']
    NUM['full_derived'] = {k: {'est': v, 'lo': float(np.percentile([x[k] for x in Vb], 2.5)) if Vb else np.nan,
                              'hi': float(np.percentile([x[k] for x in Vb], 97.5)) if Vb else np.nan} for k, v in dp.items()}
    pd.DataFrame(NUM['full_derived']).T.to_csv(f'{TAB}/table_full_derived_effects.csv')
if 'mcc_fs' in ff:
    pm = dict(zip(ff['mcc_fs']['names'], ff['mcc_fs']['vec']))
    rr = [dict(zip(r['names'], r['vec'])) for r in boot if r['name'] == 'mcc_fs']
    rs = [x['gC'] / (-x['gD']) for x in rr]
    NUM['mcc_fs_ratio'] = {'est': pm['gC'] / (-pm['gD']), 'lo': float(np.percentile(rs, 2.5)) if rs else np.nan, 'hi': float(np.percentile(rs, 97.5)) if rs else np.nan}
if 'full' in ff:
    rs = [x['fs_ratio_r'] for x in Vb] if Vb else []
    NUM['full_ratio'] = {'est': dp['fs_ratio_r'], 'lo': float(np.percentile(rs, 2.5)) if rs else np.nan, 'hi': float(np.percentile(rs, 97.5)) if rs else np.nan}

# latent classes
if 'lc3' in ff:
    def lc_summary(vec, K=3):
        p = dict(zip(M.param_names('lc|mcc_fs', K), vec))
        lg = np.r_[0.0, [p[f'w_{c}'] for c in range(1, K)]]; w = np.exp(lg - lg.max()); w /= w.sum()
        return w, p
    w, p = lc_summary(ff['lc3']['vec'])
    order_c = np.argsort(-w)
    cls = []
    for c in order_c:
        g0 = p[f'g0_{c}']
        cls.append({'weight': w[c], 'open_coop': 1 / (1 + np.exp(-g0)), **{n: p[f'{n}_{c}'] for n in ['b0', 'ba', 'bf', 'baf', 'gC', 'gD']}})
    # bootstrap: align classes to the main solution by nearest parameter vector (Hungarian)
    from scipy.optimize import linear_sum_assignment
    keyn = ['g0', 'b0', 'ba', 'bf', 'baf', 'gC', 'gD']
    ref = np.array([[p[f'{n}_{c}'] for n in keyn] for c in order_c])
    bw = []; bcls = []
    for r in boot:
        if r['name'] != 'lc3': continue
        wb, pb = lc_summary(r['vec'])
        Mb = np.array([[pb[f'{n}_{c}'] for n in keyn] for c in range(3)])
        cost = ((ref[:, None, :] - Mb[None]) ** 2).sum(-1); ri, ci = linear_sum_assignment(cost)
        bw.append(wb[ci]); bcls.append(Mb[ci])
    bw = np.array(bw); bcls = np.array(bcls)
    for j, cc in enumerate(cls):
        if len(bw):
            cc['weight_lo'], cc['weight_hi'] = np.percentile(bw[:, j], [2.5, 97.5])
            for q, n in enumerate(keyn[1:], start=1):
                cc[f'{n}_lo'], cc[f'{n}_hi'] = np.percentile(bcls[:, j, q], [2.5, 97.5])
    # posterior classification entropy
    X = M.to_torch(F); vec = torch.tensor(ff['lc3']['vec'])
    with torch.no_grad():
        eta, lp = M.eta_nodes('lc|mcc_fs', vec, X, M.GH(1), 3)
        ll = (X['m'][..., None] * M._lbern(X['y'][..., None], eta)).sum(1) + lp
        post = torch.softmax(ll, 1).numpy()
    ent = -(post * np.log(np.clip(post, 1e-300, 1))).sum(1)
    NUM['lc3'] = {'classes': cls, 'entropy_rel': float(1 - ent.sum() / (len(ent) * np.log(3))), 'mean_max_post': float(post.max(1).mean()),
                  'n_boot': int(len(bw))}
    pd.DataFrame(cls).to_csv(f'{TAB}/table_latent_classes.csv', index=False)

# ------------------------------------------------------------------ invariance
pc_ = [r for r in load('fits_percond') or [] if 'vec' in r]
lrc = [r for r in load('lr_calibration') or [] if r.get('nll') is not None]


def design_rank(model, vec, c, K=1):
    """Number of parameters locally identified in regime c: rank of the Jacobian of the linear predictor
    (at disposition nodes z=-1,1) with respect to the parameters, over that regime's decisions."""
    sel = np.where(COND == c)[0]; X = M.to_torch(M.subset(F, sel))
    gh = M.GH(2)
    v = torch.tensor(np.asarray(vec, float))
    def eta_fn(vv):
        with torch.no_grad():
            e, _ = M.eta_nodes(model, vv, X, gh, K)
            return (e * X['m'][..., None]).reshape(-1).numpy()
    h = 1e-5; cols = []
    for j in range(len(v)):
        dv = torch.zeros_like(v); dv[j] = h
        cols.append((eta_fn(v + dv) - eta_fn(v - dv)) / (2 * h))
    J = np.stack(cols, 1)
    J = J[np.abs(J).sum(1) > 0]
    s = np.linalg.svd(J / np.maximum(np.abs(J).max(0), 1e-12), compute_uv=False)
    return int((s > s[0] * 1e-8).sum())


inv_rows = []
for m in [x for x in ['null', 'selfish', 'cc', 'fs', 'bot', 'mcc', 'mcc_fs', 'mcc_net', 'mcc_rl', 'mcc_nl', 'imit', 'ewa', 'mcc_ewa', 'full', 'lc2', 'lc3'] if x in ff]:
    per = {r['tag']: r for r in pc_ if r['name'] == m and r['tag'] in CONDS}
    if len(per) < 7: continue
    K = {'lc2': 2, 'lc3': 3}.get(m, 1); mdl = M._strip(ff[m]['model'])[1] if 'model' in ff[m] else m
    model_str = ff[m].get('model', m)
    k = len(ff[m]['vec']); nll_p = ff[m]['nll']; nll_c = sum(per[c]['nll'] for c in CONDS)
    LR = 2 * (nll_p - nll_c); df_nom = 6 * k
    try:
        ranks = [design_rank(model_str, per[c]['vec'], ci, K) for ci, c in enumerate(CONDS)]
        df_eff = sum(ranks) - k
    except Exception:
        ranks = [np.nan] * 7; df_eff = np.nan
    row = {'model': m, 'k': k, 'LR': LR, 'df_nominal': df_nom, 'ranks_by_regime': ranks, 'df_effective': df_eff,
           'LR_per_df_nominal': LR / df_nom, 'LR_per_df_effective': LR / df_eff if df_eff else np.nan, 'LR_per_decision': LR / 2 / NDEC}
    ci_ = next((r for r in pc_ if r['name'] == f'ci:{m}'), None); ch_ = next((r for r in pc_ if r['name'] == f'ch:{m}'), None)
    if ci_ and ch_:
        row['LR_levels'] = 2 * (nll_p - ci_['nll']); row['LR_heterogeneity_isolation'] = 2 * (ci_['nll'] - ch_['nll'])
        row['LR_motive_slopes'] = 2 * (ch_['nll'] - nll_c)
        row['df_levels'] = 18; row['df_het'] = 18; row['df_motive'] = df_nom - 36
        row['frac_levels'] = row['LR_levels'] / LR
    # parametric-bootstrap calibration
    cal = [r for r in lrc if r['tag'].startswith(f'{m}|')]
    if cal:
        reps = sorted(set(int(r['tag'].split('|')[1]) for r in cal)); nulls = {'total': [], 'levels': [], 'het': [], 'motive': []}
        for rp in reps:
            d = {r['tag'].split('|')[2]: r['nll'] for r in cal if int(r['tag'].split('|')[1]) == rp}
            if all(x in d for x in ['pooled', 'ci', 'ch'] + [f'c{c}' for c in range(7)]):
                s7 = sum(d[f'c{c}'] for c in range(7))
                nulls['total'].append(2 * (d['pooled'] - s7)); nulls['levels'].append(2 * (d['pooled'] - d['ci']))
                nulls['het'].append(2 * (d['ci'] - d['ch'])); nulls['motive'].append(2 * (d['ch'] - s7))
        if nulls['total']:
            row['null_LR_mean'] = float(np.mean(nulls['total'])); row['null_LR_q95'] = float(np.percentile(nulls['total'], 95))
            row['n_null'] = len(nulls['total']); row['p_boot'] = (1 + sum(x >= LR for x in nulls['total'])) / (1 + len(nulls['total']))
            row['LR_excess_over_null'] = LR - row['null_LR_mean']
            for key, obs in [('levels', 'LR_levels'), ('het', 'LR_heterogeneity_isolation'), ('motive', 'LR_motive_slopes')]:
                if obs in row:
                    row[f'null_{key}_mean'] = float(np.mean(nulls[key])); row[f'p_boot_{key}'] = (1 + sum(x >= row[obs] for x in nulls[key])) / (1 + len(nulls[key]))
    # predictive discrepancy on the observed states: regime-specific vs pooled population-average P(C), rounds 2-15
    if K == 1 and m not in ('ewa', 'mcc_ewa'):
        gh = M.GH(40); X = M.to_torch(F)
        def pop_prob(vec):
            with torch.no_grad():
                e, lw = M.eta_nodes(model_str, torch.tensor(vec), X, gh)
                return (torch.sigmoid(e) * torch.exp(lw)[:, None, :]).sum(-1).numpy()
        P0 = pop_prob(ff[m]['vec']); m1 = F['m1'] > 0; dd = []
        for ci, c in enumerate(CONDS):
            Pc = pop_prob(per[c]['vec']); dd.append(np.abs(Pc - P0)[m1].mean())
        row['pred_discrepancy_mean'] = float(np.mean(dd)); row['pred_discrepancy_by_regime'] = [float(x) for x in dd]
    inv_rows.append(row)
INV = pd.DataFrame(inv_rows); INV.to_csv(f'{TAB}/table_invariance.csv', index=False)
NUM['invariance'] = INV.set_index('model').to_dict('index')

# ------------------------------------------------------------------ recovery
recv = [r for r in load('fits_recovery') or [] if 'nll' in r and r.get('nll') is not None]
if recv:
    kk = {m: len(ff[m]['vec']) for m in ff}
    gens = sorted(set(r['tag'].split('|')[0] for r in recv), key=lambda x: list(LABEL).index(x))
    cands = sorted(set(r['name'] for r in recv), key=lambda x: list(LABEL).index(x))
    for crit in ('AIC', 'BIC'):
        Mx = pd.DataFrame(0, index=gens, columns=cands)
        for g_ in gens:
            for rp in sorted(set(r['tag'] for r in recv if r['tag'].split('|')[0] == g_)):
                rs = [r for r in recv if r['tag'] == rp]
                sc = {r['name']: 2 * r['nll'] + (2 if crit == 'AIC' else np.log(NDEC)) * kk[r['name']] for r in rs}
                Mx.loc[g_, min(sc, key=sc.get)] += 1
        Mx.to_csv(f'{TAB}/table_recovery_{crit}.csv')
        NUM[f'recovery_{crit}'] = {g_: int(Mx.loc[g_, g_]) if g_ in Mx.columns else None for g_ in gens}
        NUM[f'recovery_{crit}_matrix'] = Mx.to_dict('index')
    NUM['recovery_reps'] = int(len(set(r['tag'] for r in recv)) / max(len(gens), 1))

# ------------------------------------------------------------------ closed loop
sims = [r for r in (load('sim_closed_loop') or []) + [x for x in (load('sim_boot') or []) if x.get('tag') == 'boot_all_data'] if 'error' not in r]
NUM['sim_errors'] = sum('error' in r for r in (load('sim_closed_loop') or []))
href = load('human_reference')
if sims and href:
    Hg = {c: np.array(href[c]['coop_groups']) for c in CONDS}
    H = np.array([Hg[c][:, -1].mean() for c in CONDS]); Hp = np.array([href[c]['coop_pooled'][-1] for c in CONDS])
    NUM['human_final_groupmean'] = dict(zip(SHORT, H)); NUM['human_final_pooled'] = dict(zip(SHORT, Hp))
    NUM['human_final_group_se'] = {s: float(Hg[c][:, -1].std(ddof=1) / np.sqrt(len(Hg[c]))) for s, c in zip(SHORT, CONDS)}
    Hd = np.array([np.mean(href[c]['density'][-1]) for c in CONDS])
    # human bootstrap of the reference (groups resampled within regime)
    HB = np.array([[Hg[c][rng.integers(0, len(Hg[c]), len(Hg[c])), -1].mean() for c in CONDS] for _ in range(4000)])
    def vec_of(model, tag, var='main', rep=0, key=lambda r: r['coop_mean'][-1]):
        d = {r['cond']: key(r) for r in sims if r['model'] == model and r['tag'] == tag and r.get('variant', 'main') == var and r.get('rep', 0) == rep}
        return np.array([d.get(c, np.nan) for c in range(7)])
    from scipy.stats import spearmanr
    rows = []
    combos = sorted(set((r['model'], r['tag'], r.get('variant', 'main')) for r in sims if r['tag'] != 'boot_all_data'))
    for (m, tag, var) in combos:
        v = vec_of(m, tag, var)
        if np.isnan(v).any(): continue
        err = v - H; mae = np.mean(np.abs(err))
        traj = np.array([[r['coop_mean'] for r in sims if r['model'] == m and r['tag'] == tag and r.get('variant', 'main') == var and r['cond'] == c and r.get('rep', 0) == 0][0] for c in range(7)])
        Ht = np.array([Hg[c].mean(0) for c in CONDS])
        dens = vec_of(m, tag, var, key=lambda r: r['density_mean'][-1])
        mb = np.abs(v[None] - HB).mean(1)
        rows.append({'model': m, 'tag': tag, 'variant': var, 'MAE': mae, 'MAE_lo': np.percentile(mb, 2.5), 'MAE_hi': np.percentile(mb, 97.5),
                     'rank_corr': spearmanr(v, H)[0], 'traj_RMSE': float(np.sqrt(np.mean((traj - Ht) ** 2))),
                     'density_MAE': float(np.mean(np.abs(dens - Hd))), **{f'err_{s}': e for s, e in zip(SHORT, err)},
                     **{f'sim_{s}': x for s, x in zip(SHORT, v)}})
    CL = pd.DataFrame(rows); CL.to_csv(f'{TAB}/table_closed_loop.csv', index=False)
    NUM['closed_loop'] = {f'{r.model}|{r.tag}|{r.variant}': r._asdict() for r in CL.itertuples(index=False)}
    # paired MAE differences with human-reference resampling
    def mae_b(m, tag, var='main'):
        v = vec_of(m, tag, var); return np.abs(v[None] - HB).mean(1)
    pdiff = {}
    for a, b, tag in [('full', 'bot', 'loco'), ('full', 'bot', 'baseline_trained'), ('bot', 'published', None), ('pub_lag', 'published', None),
                      ('pub_contemp', 'published', None), ('pub_lag', 'pub_contemp', 'baseline_trained'), ('bot', 'pub_lag', 'baseline_trained'),
                      ('full', 'lc3', 'loco'), ('lc3', 'bot', 'loco'), ('pub_lag', 'pub_contemp', 'loco'), ('bot', 'pub_lag', 'loco'), ('full', 'mcc_fs', 'loco')]:
        ta = tag or 'baseline_trained'; tb = tag if b != 'published' else 'published'
        try:
            d = mae_b(a, ta) - mae_b(b, tb)
            pdiff[f'{a}[{ta}]-{b}[{tb}]'] = {'diff': float(np.mean(np.abs(vec_of(a, ta) - H)) - np.mean(np.abs(vec_of(b, tb) - H))),
                                             'lo': float(np.percentile(d, 2.5)), 'hi': float(np.percentile(d, 97.5))}
        except Exception:
            pass
    NUM['closed_loop_paired'] = pdiff
    # parameter uncertainty (bootstrap refits on all data) combined with human resampling
    pu = {}
    for m in ('bot', 'full'):
        reps = sorted(set(r['rep'] for r in sims if r['tag'] == 'boot_all_data' and r['model'] == m))
        if not reps: continue
        Vb = np.array([vec_of(m, 'boot_all_data', rep=rp) for rp in reps]); Vb = Vb[~np.isnan(Vb).any(1)]
        jb = rng.integers(0, len(HB), len(Vb))
        maes = np.abs(Vb - HB[jb]).mean(1)
        pu[m] = {'MAE_all_data': float(np.mean(np.abs(vec_of(m, 'all_data') - H))), 'lo': float(np.percentile(maes, 2.5)), 'hi': float(np.percentile(maes, 97.5)),
                 'sim_sd_by_regime': Vb.std(0).tolist(), 'n': int(len(Vb))}
    NUM['closed_loop_param_uncertainty'] = pu
    NUM['mcse_final_typical'] = float(np.median([r['coop_final_mcse'] for r in sims if r['tag'] in ('loco', 'baseline_trained')]))
    # network calibration for the composite model (LORO-trained) and the published simulator
    netcal = {}
    for m, tag in [('full', 'loco'), ('published', 'published'), ('bot', 'loco')]:
        d = {}
        for ci, c in enumerate(CONDS):
            rr = [r for r in sims if r['model'] == m and r['tag'] == tag and r.get('variant', 'main') == 'main' and r['cond'] == ci]
            if rr: d[SHORT[ci]] = {'density_sim': rr[0]['density_mean'], 'density_hum': href[c]['density'], 'coop_sim': rr[0]['coop_mean'],
                                   'coop_hum': Hg[c].mean(0).tolist(), 'f_prevD_sim': rr[0]['f_prevD'], 'kD_sim': rr[0]['kD'], 'kC_sim': rr[0]['kC'],
                                   'welfare': rr[0]['welfare'], 'n_rec': rr[0]['n_rec'], 'n_change': rr[0]['n_change']}
        netcal[f'{m}|{tag}'] = d
    json.dump(netcal, open(f'{TAB}/network_calibration.json', 'w'), default=float)

# ------------------------------------------------------------------ channel neutralisation
ko = [r for r in (load('sim_knockout') or []) + [x for x in (load('sim_boot') or []) if x.get('tag') == 'ko_boot'] if 'error' not in r]
if ko and href:
    def kv(tag, k, c, rep=0):
        rr = [r for r in ko if r['tag'] == tag and r['ko'] == k and r['cond'] == c and r.get('rep', 0) == rep]
        return rr[0]['coop_mean'][-1] if rr else np.nan
    gaps = {'graphnet_static': (3, 0), 'encouragement_static': (4, 0), 'static_maxconn': (0, 6)}
    hum_gap = {g: H[a] - H[b] for g, (a, b) in gaps.items()}
    NUM['human_gaps'] = hum_gap
    kres = {}
    for tag in ('ko_index', 'ko_prob', 'ko_lc3'):
        keys = sorted(set(r['ko'] for r in ko if r['tag'] == tag))
        for g, (a, b) in gaps.items():
            base = kv(tag, 'none', a) - kv(tag, 'none', b)
            for k in keys:
                gk = kv(tag, k, a) - kv(tag, k, b)
                kres[f'{tag}|{g}|{k}'] = {'sim_gap': gk, 'base_gap': base, 'share_removed': 1 - gk / base if base else np.nan}
    # Shapley decomposition over the five channels (probability-preserving estimand)
    chs = ['cc', 'scale', 'netfb', 'rl', 'persist']
    def gap_of(sub, g):
        a, b = gaps[g]; k = '+'.join([c for c in chs if c in sub]) or 'none'
        return kv('ko_prob', k, a) - kv('ko_prob', k, b)
    shap = {}
    from math import factorial
    for g in gaps:
        base = gap_of((), g); full_rm = gap_of(tuple(chs), g)
        sv = {}
        for c in chs:
            others = [x for x in chs if x != c]; s = 0
            for r_ in range(len(others) + 1):
                for S_ in itertools.combinations(others, r_):
                    wgt = factorial(len(S_)) * factorial(len(chs) - len(S_) - 1) / factorial(len(chs))
                    s += wgt * ((gap_of(S_, g)) - gap_of(S_ + (c,), g))   # reduction in gap when c removed
            sv[c] = s
        shap[g] = {'base_gap': base, 'all_removed_gap': full_rm, 'shapley_gap_reduction': sv,
                   'shapley_share': {c: v / base for c, v in sv.items()} if base else {}}
    NUM['ko'] = kres; NUM['shapley'] = shap
    # bootstrap of single-channel shares
    kb = [r for r in ko if r['tag'] == 'ko_boot']
    if kb:
        reps = sorted(set(r['rep'] for r in kb)); bs = {}
        for g, (a, b) in [('graphnet_static', (3, 0)), ('encouragement_static', (4, 0)), ('static_maxconn', (0, 6))]:
            for k in ('cc', 'scale'):
                vals = []; basev = []
                for rp in reps:
                    b0 = kv('ko_boot', 'none', a, rp) - kv('ko_boot', 'none', b, rp); b1 = kv('ko_boot', k, a, rp) - kv('ko_boot', k, b, rp)
                    if np.isfinite(b0) and np.isfinite(b1) and b0 != 0: vals.append(1 - b1 / b0); basev.append(b0)
                bs[f'{g}|{k}'] = {'lo': float(np.percentile(vals, 2.5)), 'hi': float(np.percentile(vals, 97.5)), 'median': float(np.median(vals)),
                                  'base_gap_lo': float(np.percentile(basev, 2.5)), 'base_gap_hi': float(np.percentile(basev, 97.5)), 'n': len(vals)}
        NUM['ko_boot'] = bs
    pd.DataFrame(kres).T.to_csv(f'{TAB}/table_neutralisation.csv')

# ------------------------------------------------------------------ state support (k, f) for previous-round defectors
sup = {}
m1 = (F['m1'] > 0) & (F['alag'] == 0)
for ci, s in enumerate(SHORT):
    sel = m1 & (F['cond'][:, None] == ci)
    kbin = np.digitize(F['k'][sel], [1, 4, 8, 12]); fbin = np.digitize(F['f'][sel], [0.25, 0.5, 0.75, 1.0])
    tab = np.zeros((5, 5), int); np.add.at(tab, (kbin, fbin), 1)
    sup[s] = tab.tolist()
json.dump(sup, open(f'{TAB}/state_support_prev_defectors.json', 'w'))
NUM['support_graphnet_prevD_f_le_025'] = int(((F['cond'][:, None] == 3) & m1 & (F['f'] <= 0.25) & (F['k'] > 0)).sum())
NUM['support_maxconn_prevD_f_le_025'] = int(((F['cond'][:, None] == 6) & m1 & (F['f'] <= 0.25) & (F['k'] > 0)).sum())

# acceptance model
acc = load('acceptance_model')
if acc: NUM['acceptance'] = acc
if acc:
    # transport check: observed P(tie changes | recommended) by regime x edge type x valence versus the
    # baseline-trained acceptance model averaged over the two possible deciders (actual degrees and round)
    w = np.array(acc['coef']); A_ = PANEL['A'].astype(int); ACT_ = PANEL['ACT'].astype(int); REC_ = PANEL['REC']; CI_ = PANEL['CONDI']
    iu = np.triu_indices(16, 1); sg = lambda x: 1 / (1 + np.exp(-x)); rows = []
    for ci, c in enumerate(CONDS):
        obs = {}; pre = {}
        for g in np.where(CI_ == ci)[0]:
            for t in range(14):
                rc = REC_[g, t][iu] != 0
                if not rc.any(): continue
                ai, aj = ACT_[g, t][iu[0]], ACT_[g, t][iu[1]]; st = A_[g, t][iu]; chg = A_[g, t + 1][iu] != st
                k = A_[g, t].sum(-1); ki, kj = k[iu[0]], k[iu[1]]; val = 1 - st
                p_ = 0.5 * sg(w[val * 4 + ai * 2 + aj] + w[8] * ki + w[9] * t / 14) + 0.5 * sg(w[val * 4 + aj * 2 + ai] + w[8] * kj + w[9] * t / 14)
                typ = np.where((ai == 1) & (aj == 1), 0, np.where((ai == 0) & (aj == 0), 2, 1))
                for ty in range(3):
                    for v in range(2):
                        mm = rc & (typ == ty) & (val == v)
                        obs.setdefault((ty, v), []).extend(chg[mm].tolist()); pre.setdefault((ty, v), []).extend(p_[mm].tolist())
        for (ty, v), o in obs.items():
            if len(o) >= 30:
                rows.append([c, ['C-C', 'C-D', 'D-D'][ty], ['delete', 'add'][v], len(o), float(np.mean(o)), float(np.mean(pre[(ty, v)])),
                             float(np.mean(pre[(ty, v)]) - np.mean(o))])
    AT = pd.DataFrame(rows, columns=['regime', 'type', 'valence', 'n_rec', 'observed', 'predicted', 'error'])
    AT.to_csv(f'{TAB}/table_acceptance_transport.csv', index=False)
    NUM['acceptance_transport_mae_by_regime'] = AT.assign(ae=AT.error.abs()).groupby('regime').apply(
        lambda d: pd.Series({'mae_cell': d.ae.mean(), 'mae_weighted': np.average(d.ae, weights=d.n_rec)})).to_dict('index')
    NUM['acceptance_transport_max_abs'] = AT.loc[AT.error.abs().idxmax()].to_dict()


# ------------------------------------------------------------------ Extended Data Table 1: descriptives (participant-pooled and group-equal)
A_ = PANEL['A'].astype(int); ACT_ = PANEL['ACT'].astype(int); CH_ = PANEL['CHOICE'].astype(float); HUM_ = PANEL['HUM']; FE_ = PANEL['FEAS']
PR_ = PANEL['PAYREC']; CI_ = PANEL['CONDI']; CH_[~HUM_] = np.nan
rows = []
for ci, c in enumerate(CONDS):
    gs = np.where(CI_ == ci)[0]; hm = HUM_[gs]
    grp_final = [np.nanmean(CH_[g, 14]) for g in gs]; grp_first = [np.nanmean(CH_[g, 0]) for g in gs]
    payC = np.mean([np.nanmean(np.where(HUM_[g] & (CH_[g] == 1), PR_[g], np.nan)) for g in gs]); payD = np.mean([np.nanmean(np.where(HUM_[g] & (CH_[g] == 0), PR_[g], np.nan)) for g in gs])  # group-equal, as Fig. 1b
    dgt = sum(np.nanmean(np.where(hm[:, t] & (CH_[gs, t] == 0), PR_[gs, t], np.nan)) > np.nanmean(np.where(hm[:, t] & (CH_[gs, t] == 1), PR_[gs, t], np.nan)) for t in range(15))
    sel = (F['cond'] == ci)[:, None] & (F['m1'] > 0)
    pcc = F['y'][sel & (F['alag'] == 1)].mean(); pcd = F['y'][sel & (F['alag'] == 0)].mean()
    shD = F['f'][sel & (F['alag'] == 0) & (F['k'] > 0)].mean(); kD = F['k'][sel & (F['alag'] == 0)].mean(); kC = F['k'][sel & (F['alag'] == 1)].mean()
    rows.append({'regime': c, 'groups': len(gs), 'participants': int(hm.any(1).sum()), 'human_decisions': int(hm.sum()),
                 'infeasible': int((hm & ~FE_[gs]).sum()), 'participants_replaced': int((hm.any(1) & (~hm).any(1)).sum()),
                 'coop_r1_pooled': np.nanmean(CH_[gs, 0]), 'coop_r1_group': np.mean(grp_first), 'coop_r15_pooled': np.nanmean(CH_[gs, 14]),
                 'coop_r15_group': np.mean(grp_final), 'pay_coop': payC, 'pay_def': payD, 'rounds_D_gt_C': int(dgt),
                 'P_C_after_C': pcc, 'P_C_after_D': pcd, 'share_seen_prev_D': shD, 'degree_prev_D': kD, 'degree_prev_C': kC})
ED1 = pd.DataFrame(rows); ED1.to_csv(f'{TAB}/ed_table1_descriptives.csv', index=False)
NUM['descriptives'] = ED1.set_index('regime').to_dict('index')

json.dump(NUM, open(f'{TAB}/paper_numbers.json', 'w'), indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else float(o))
print('wrote', len(NUM), 'entries')
