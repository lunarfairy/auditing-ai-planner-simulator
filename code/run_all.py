"""End-to-end analysis pipeline.

Usage:  python reconstruct.py --osf <osf dir>      # raw OSF logs -> panel.npz (+ audit files)
        python run_all.py [--procs 48] [--quick] [--stages rep,quad,fit,loco,inv,lrcal,boot,rec,sim,ko]
Every output is written to results/<name>.json as {"meta": {...provenance...}, "results": ...}.
--quick runs a reduced configuration (few models, few replicates) for smoke testing (~10 min on 4 cores).
"""
import os, sys, json, time, argparse, zlib, hashlib, platform
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
import numpy as np, torch
torch.set_num_threads(1)
import multiprocessing as mp
import models as M
import sim as S

ap = argparse.ArgumentParser()
ap.add_argument('--quick', action='store_true'); ap.add_argument('--procs', type=int, default=8)
ap.add_argument('--stages', default='rep,quad,fit,loco,inv,lrcal,boot,rec,sim,ko,simboot')
ap.add_argument('--panel', default=None); ap.add_argument('--out', default='results')
ap.add_argument('--worker', nargs=2, default=None)
args, _ = ap.parse_known_args()
QUICK = args.quick; OUT = args.out; os.makedirs(OUT, exist_ok=True)
t0 = time.time()
def log(*a):
    print(f'[{time.time()-t0:8.1f}s]', *a, flush=True)

PANEL_PATH = M.default_panel_path() if args.panel is None else args.panel
CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PANEL = M.load_panel(PANEL_PATH)
F = M.build_features(PANEL)
NP = F['y'].shape[0]; ALL = np.arange(NP)
CONDS = M.COND_ORDER; BASELINE = [0, 1, 2]
A, ACT, HUM, REC, CONDI = PANEL['A'], PANEL['ACT'], PANEL['HUM'], PANEL['REC'], PANEL['CONDI']
G = A.shape[0]
CODE_SHA = {f: hashlib.sha256(open(os.path.join(CODE_DIR, f), 'rb').read()).hexdigest()[:16] for f in ['models.py', 'sim.py', 'run_all.py']}
META = {'code_sha256_16': CODE_SHA, 'panel_sha256': hashlib.sha256(open(PANEL_PATH, 'rb').read()).hexdigest(),
        'python': platform.python_version(), 'numpy': np.__version__, 'torch': torch.__version__,
        'args': vars(args), 'quadrature': 'pseudo-adaptive Gauss-Hermite, 40 nodes, 3 re-centrings'}

def save(name, obj):
    json.dump({'meta': {**META, 'written': time.strftime('%Y-%m-%d %H:%M:%S')}, 'results': obj},
              open(f'{OUT}/{name}.json', 'w'), default=float)

def load(name):
    return json.load(open(f'{OUT}/{name}.json'))['results']

# name: (model string, K, starts)
SPECS = {
    'null': ('null', 1, 1), 'selfish': ('selfish', 1, 1), 'cc': ('cc', 1, 1), 'fs': ('fs', 1, 1),
    'bot': ('bot', 1, 1), 'bot_contemp': ('bot_contemp', 1, 1), 'pub_lag': ('nt:bot', 1, 1), 'pub_contemp': ('nt:bot_contemp', 1, 1),
    'mcc': ('mcc', 1, 1), 'mcc_fs': ('mcc_fs', 1, 2), 'mcc_net': ('mcc_net', 1, 1), 'mcc_rl': ('mcc_rl', 1, 1),
    'mcc_nl': ('mcc_nl', 1, 1), 'imit': ('imit', 1, 1), 'mcc_imit': ('mcc_imit', 1, 1),
    'ewa': ('ewa', 1, 8), 'mcc_ewa': ('mcc_ewa', 1, 8), 'full': ('full', 1, 3),
    'full-scale': ('full-scale', 1, 1), 'full-netfb': ('full-netfb', 1, 1), 'full-rl': ('full-rl', 1, 1),
    'full-int': ('full-int', 1, 1), 'full-persist': ('full-persist', 1, 1), 'full-history': ('full-history', 1, 1),
    'lc2': ('lc|mcc_fs', 2, 12), 'lc3': ('lc|mcc_fs', 3, 20),
}
if QUICK:
    SPECS = {k: SPECS[k] for k in ['null', 'bot', 'pub_lag', 'pub_contemp', 'mcc_fs', 'full', 'lc2']}
    SPECS['lc2'] = ('lc|mcc_fs', 2, 3)
INV = [m for m in ['null', 'selfish', 'cc', 'fs', 'bot', 'mcc', 'mcc_fs', 'mcc_net', 'mcc_rl', 'mcc_nl', 'imit', 'ewa', 'mcc_ewa',
                   'full', 'lc2', 'lc3'] if m in SPECS]


def idx_of(conds=None, groups=None):
    if groups is not None:
        return np.concatenate([np.where(F['group'] == g)[0] for g in groups])
    return np.where(np.isin(F['cond'], conds))[0]


def fit_task(task):
    name, train_idx, extra = task
    model, K, starts = extra.get('spec', SPECS.get(name))
    if 'starts' in extra: starts = extra['starts']
    Fx = extra.get('F', F)
    X = M.to_torch(M.subset(Fx, train_idx))
    t1 = time.time()
    res = M.fit(model, X, K, starts=starts, seed=extra.get('seed', 0), v0=extra.get('v0'))
    out = {'name': name, 'model': model, 'nll': res['nll'], 'vec': res['vec'].numpy().tolist(), 'names': res['names'],
           'n_dec': float(X['m'].sum()), 'n_part': int(len(train_idx)), 'tag': extra.get('tag'), 'grad_max': res['grad_max'],
           'start_nlls': res['start_nlls'], 'secs': time.time() - t1}
    if extra.get('se'):
        out['se'] = M.hessian_se(model, res['vec'], X, res['gh'], K).tolist()
    if 'test_idx' in extra:
        Xt = M.to_torch(M.subset(Fx, extra['test_idx']))
        out['test_ll_player'] = M.test_loglik(model, res['vec'], Xt, K).tolist()
        out['test_preq'] = M.prequential(model, res['vec'], Xt, K).tolist()
        out['test_idx'] = np.asarray(extra['test_idx']).tolist()
    return out


def safe_task(task):
    try:
        return fit_task(task)
    except Exception as e:
        import traceback
        return {'name': task[0], 'tag': task[2].get('tag'), 'error': traceback.format_exc()[-1500:]}


def pmap(fn, tasks):
    """Parallel map. Linux: fork pool. Elsewhere (e.g. Windows sandboxes without named pipes): independent
    worker subprocesses that exchange pickled task shards through files (python run_all.py --worker ...)."""
    if args.procs <= 1 or len(tasks) == 1:
        return [fn(t) for t in tasks]
    if 'fork' in mp.get_all_start_methods():
        with mp.get_context('fork').Pool(min(args.procs, len(tasks)), maxtasksperchild=50) as pool:
            return pool.map(fn, tasks, chunksize=1)
    import pickle, subprocess, tempfile
    nw = min(args.procs, len(tasks)); tmp = tempfile.mkdtemp(prefix='pmap_', dir='.')
    order = list(range(len(tasks)))
    shards = [order[w::nw] for w in range(nw)]
    procs = []
    for w, sh in enumerate(shards):
        pickle.dump((fn.__name__, [tasks[j] for j in sh]), open(f'{tmp}/in_{w}.pkl', 'wb'))
        env = dict(os.environ); env['PYTHONPATH'] = CODE_DIR
        procs.append(subprocess.Popen([sys.executable, os.path.join(CODE_DIR, 'run_all.py'), '--worker', f'{tmp}/in_{w}.pkl', f'{tmp}/out_{w}.pkl',
                                       '--panel', PANEL_PATH, '--out', OUT] + (['--quick'] if QUICK else []),
                                      env=env, stdout=open(f'{tmp}/log_{w}.txt', 'w'), stderr=subprocess.STDOUT))
    for pr in procs: pr.wait()
    out = [None] * len(tasks)
    for w, sh in enumerate(shards):
        try:
            res = pickle.load(open(f'{tmp}/out_{w}.pkl', 'rb'))
        except Exception:
            res = [{'error': 'worker failed: ' + open(f'{tmp}/log_{w}.txt').read()[-1000:]}] * len(sh)
        for j, r in zip(sh, res): out[j] = r
    return out


# ------------------------------------------------------------------ 1. published GLMM replication and timing contrasts
def glmm_ri(Xm, y, pid, Q=40):
    """Random-intercept logit with pseudo-adaptive GH (Q nodes); returns coef, se, sd, nll, per-participant ll."""
    uid, inv = np.unique(pid, return_inverse=True); P_ = len(uid)
    Xt = torch.tensor(np.c_[np.ones(len(y)), Xm]); yt = torch.tensor(y, dtype=torch.float64); inv_t = torch.tensor(inv)
    def ll_nodes(v, x, lw):
        eta = (Xt @ v[:-1])[:, None] + torch.exp(v[-1]) * x[inv_t]
        S_ = torch.zeros(P_, x.shape[1], dtype=torch.float64).index_add_(0, inv_t, M._lbern(yt[:, None], eta))
        return torch.logsumexp(S_ + lw, 1)
    gh = M.GH(30); x = gh.x.expand(P_, -1); lw = gh.lw.expand(P_, -1)
    v = torch.zeros(Xt.shape[1] + 1, requires_grad=True)
    for it in range(4):
        opt = torch.optim.LBFGS([v], max_iter=500, line_search_fn='strong_wolfe', tolerance_grad=1e-10, tolerance_change=1e-13)
        def cl():
            opt.zero_grad(); l = -ll_nodes(v, x, lw).sum(); l.backward(); return l
        for _ in range(4): opt.step(cl)
        with torch.no_grad():   # re-centre nodes on each participant's posterior
            g2 = M.GH(200); eta = (Xt @ v[:-1])[:, None] + torch.exp(v[-1]) * g2.x
            S_ = torch.zeros(P_, 200, dtype=torch.float64).index_add_(0, inv_t, M._lbern(yt[:, None], eta)) + g2.lw
            w = torch.softmax(S_, 1); mu = (w * g2.x).sum(1); sd = torch.sqrt(torch.clamp((w * g2.x ** 2).sum(1) - mu ** 2, min=1e-6))
            ag = M.AGH(mu.numpy(), sd.numpy(), Q); x, lw = ag.x, ag.lw
    f = lambda vv: -ll_nodes(vv, x, lw).sum()
    H = torch.autograd.functional.hessian(f, v.detach())
    se = torch.sqrt(torch.diag(torch.linalg.inv(H))).numpy()
    with torch.no_grad():
        llp = ll_nodes(v.detach(), x, lw).numpy()
    return v.detach().numpy(), se, float(-llp.sum()), llp, uid


def stage_rep():
    base_g = np.where(np.isin(CONDI, BASELINE))[0]
    BREL = PANEL['BREL']; rows = []
    for g in base_g:
        for t in range(1, 15):
            for i in range(16):
                if HUM[g, t, i]:
                    k = A[g, t, i].sum(); nsame = (A[g, t, i] * ACT[g, t]).sum(); nobs = (A[g, t, i] * ACT[g, t - 1]).sum()
                    rows.append([g, i, t, PANEL['CHOICE'][g, t, i], *BREL[g, t, i], k, nsame, nsame / k if k else 0, nobs,
                                 nobs / k if k else 0, CONDI[g]])
    R = np.array(rows, float); pid = R[:, 0] * 100 + R[:, 1]; y = R[:, 3]; grp = R[:, 0]
    def z(x): return (x - x.mean()) / x.std(ddof=1)
    specs = {'released_columns': (4, 5, 6), 'reconstructed_contemporaneous': (7, 8, 9), 'reconstructed_lagged': (7, 10, 11)}
    rep = {'published': {'Intercept': 1.368842, 'Scaled_Num_Neighbors': -0.750303, 'Scaled_Num_Coop_Neighbors': 1.161278,
                         'Scaled_Frac_Coop_Neighbors': 0.464628}, 'n': int(len(y))}
    llp = {}
    for nm, (a, b, c) in specs.items():
        Xm = np.c_[z(R[:, a]), z(R[:, b]), z(R[:, c])]
        v, se, nll, lp, uid = glmm_ri(Xm, y, pid)
        Xr = np.c_[R[:, a], R[:, b], R[:, c]]
        vr, ser, _, _, _ = glmm_ri(Xr, y, pid)
        rep[nm] = {'coef': v[:-1].tolist(), 'se': se[:-1].tolist(), 'sd_re': float(np.exp(v[-1])), 'nll': nll,
                   'coef_raw': vr[:-1].tolist(), 'se_raw': ser[:-1].tolist(), 'sd_cov': [float(R[:, j].std(ddof=1)) for j in (a, b, c)]}
        llp[nm] = lp
        log('rep', nm, np.round(v[:-1], 3), 'nll', round(nll, 2))
    ugrp = np.array([int(u // 100) for u in uid]); gs = np.unique(ugrp); rng = np.random.default_rng(7)
    contrasts = {'released_minus_lagged': ('released_columns', 'reconstructed_lagged'),
                 'contemp_minus_lagged': ('reconstructed_contemporaneous', 'reconstructed_lagged'),
                 'released_minus_contemp': ('released_columns', 'reconstructed_contemporaneous')}
    rep['contrasts'] = {}
    for cn, (a_, b_) in contrasts.items():
        d = llp[b_] - llp[a_]            # positive = lagged/second fits better
        bs = []
        for _ in range(2000):
            s_ = rng.choice(gs, len(gs), replace=True)
            bs.append(sum(d[ugrp == g_].sum() for g_ in s_))
        rep['contrasts'][cn] = {'delta_loglik': float(d.sum()), 'cluster_boot_se': float(np.std(bs, ddof=1)),
                                'ci95': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                'vuong_z_participant': float(d.sum() / (np.sqrt(len(d)) * d.std(ddof=1)))}
    agree = {}
    for ci in BASELINE:
        s = R[:, -1] == ci
        agree[CONDS[ci]] = {'k': float((R[s, 4] == R[s, 7]).mean()), 'nC_same': float((R[s, 5] == R[s, 8]).mean()),
                            'nC_lag': float((R[s, 5] == R[s, 10]).mean())}
    rep['column_agreement'] = agree
    save('replication', rep)


# ------------------------------------------------------------------ 2. quadrature convergence
def quad_task(name):
    model, K, starts = SPECS[name]
    X = M.to_torch(F); out = {'name': name}
    r40 = M.fit(model, X, K, starts=starts)
    v = r40['vec']
    with torch.no_grad():
        out['fixed_at_agh40'] = {**{f'GH{q}': float(-M.player_loglik(model, v, X, M.GH(q)).sum()) for q in (30, 60, 120, 200, 240)},
                                 **{f'AGH{q}': float(-M.player_loglik(model, v, X, M.adapt(model, v, X, q)).sum()) for q in (10, 20, 40, 80)}}
    out['grad_max_agh40'] = r40['grad_max']
    _, g80 = M.objective_and_grad(model, v.numpy(), X, M.adapt(model, v, X, 80))
    out['grad_max_agh80'] = float(np.abs(g80).max())
    # estimate obtained with the original fixed 30-node rule, evaluated accurately
    gh30 = M.GH(30)
    v30 = M._optimise(model, X, gh30, K, M.init_vec(model, K), 400)
    with torch.no_grad():
        out['gh30_estimate'] = {'nll_gh30': float(-M.player_loglik(model, v30, X, gh30).sum()),
                                'nll_accurate': float(-M.player_loglik(model, v30, X, M.adapt(model, v30, X, 80)).sum())}
    _, g = M.objective_and_grad(model, v30.numpy(), X, M.adapt(model, v30, X, 80))
    out['gh30_estimate']['grad_max_accurate'] = float(np.abs(g).max())
    r80 = M.fit(model, X, K, starts=1, v0=v.numpy(), Q=80)
    out['names'] = r40['names']; out['vec_agh40'] = v.numpy().tolist(); out['vec_gh30'] = v30.numpy().tolist(); out['vec_agh80'] = r80['vec'].numpy().tolist()
    out['nll_agh40'] = r40['nll']; out['nll_agh80_refit'] = r80['nll']
    return out


# ------------------------------------------------------------------ helpers for simulation
def fit_acceptance():
    DEC = PANEL['DEC']; k_ = DEC[:, 0].astype(int); t_ = DEC[:, 1].astype(int); dec = DEC[:, 4].astype(int)
    keep = HUM[k_, t_, dec]
    k_, t_, dec, D_ = k_[keep], t_[keep], dec[keep], DEC[keep]
    kdec = A[k_, t_, dec].sum(-1); val = (D_[:, 3] == 1).astype(int); ad = D_[:, 6].astype(int); ar = D_[:, 7].astype(int); yacc = D_[:, 8]
    Xa = np.zeros((len(yacc), 8)); Xa[np.arange(len(yacc)), val * 4 + ad * 2 + ar] = 1
    Xa = np.c_[Xa, kdec, t_ / 14]
    Xt_ = torch.tensor(Xa); yt_ = torch.tensor(yacc); w = torch.zeros(Xa.shape[1], requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=500, line_search_fn='strong_wolfe')
    def cl():
        opt.zero_grad(); l = -M._lbern(yt_, Xt_ @ w).sum(); l.backward(); return l
    for _ in range(3): opt.step(cl)
    H = torch.autograd.functional.hessian(lambda w_: -M._lbern(yt_, Xt_ @ w_).sum(), w.detach())
    wv = w.detach().numpy(); se = np.sqrt(np.diag(np.linalg.inv(H.numpy())))
    # group-clustered sandwich SE
    p_ = 1 / (1 + np.exp(-Xa @ wv)); sc = Xa * (yacc - p_)[:, None]; Hinv = np.linalg.inv(H.numpy())
    gk = k_; Bm = sum(np.outer(sc[gk == g].sum(0), sc[gk == g].sum(0)) for g in np.unique(gk))
    se_cl = np.sqrt(np.diag(Hinv @ Bm @ Hinv))
    return {'coef': wv.tolist(), 'se': se.tolist(), 'se_cluster': se_cl.tolist(), 'n': int(len(yacc)),
            'labels': [f'val{v}_dec{d}_ref{r}' for v in (0, 1) for d in (0, 1) for r in (0, 1)] + ['k_dec', 'tau']}


IU = np.triu_indices(16, 1)

def log_tables(c):
    """Empirical P(recommend | round, type, status) and P(change | recommended, type, status) for condition c."""
    tab = np.zeros((14, 3, 2)); cnt = np.zeros((14, 3, 2)); ch = np.zeros((3, 2)); rc_ = np.zeros((3, 2))
    for g in np.where(CONDI == c)[0]:
        for t in range(14):
            typ = S.edge_type(ACT[g, t][None])[0]; st = A[g, t][IU]; rc = REC[g, t][IU] != 0; chg = A[g, t + 1][IU] != st
            np.add.at(tab, (t, typ, st), rc); np.add.at(cnt, (t, typ, st), 1)
            np.add.at(ch, (typ, st), rc & chg); np.add.at(rc_, (typ, st), rc)
    pooled = tab.sum(0) / np.maximum(cnt.sum(0), 1)
    return np.where(cnt > 0, tab / np.maximum(cnt, 1), pooled[None]), cnt, ch / np.maximum(rc_, 1), rc_


def fit_logit_surrogate(c=3):
    """GraphNet surrogate B: per (type,status) logistic regression on [1, tau, kmin/15, kmax/15]."""
    Z = {(ty, s): [] for ty in range(3) for s in range(2)}; Yv = {k: [] for k in Z}
    for g in np.where(CONDI == c)[0]:
        for t in range(14):
            typ = S.edge_type(ACT[g, t][None])[0]; st = A[g, t][IU]; rc = (REC[g, t][IU] != 0).astype(float)
            k = A[g, t].sum(-1); ki, kj = k[IU[0]], k[IU[1]]
            z = np.c_[np.ones(len(st)), np.full(len(st), t / 14), np.minimum(ki, kj) / 15, np.maximum(ki, kj) / 15]
            for ty in range(3):
                for s in range(2):
                    mm = (typ == ty) & (st == s); Z[(ty, s)].append(z[mm]); Yv[(ty, s)].append(rc[mm])
    W = np.zeros((3, 2, 4))
    for key in Z:
        Xz = np.concatenate(Z[key]); yz = np.concatenate(Yv[key]); w = np.zeros(4)
        for _ in range(50):
            p_ = 1 / (1 + np.exp(-Xz @ w)); Hs = (Xz * (p_ * (1 - p_))[:, None]).T @ Xz + 1e-3 * np.eye(4)
            w = w + np.linalg.solve(Hs, Xz.T @ (yz - p_) - 1e-3 * w)
        W[key] = w
    return W


def planner_specs():
    tabs_path = os.path.join(CODE_DIR, 'si_planner_tables.json') if os.path.exists(os.path.join(CODE_DIR, 'si_planner_tables.json')) else 'si_planner_tables.json'
    tabs = json.load(open(tabs_path))
    TE = np.zeros((14, 3, 2)); TN = np.zeros((14, 3, 2))
    for k, ty in enumerate(['CC', 'CD', 'DD']):
        for (t, add, dele) in tabs['encouragement'][ty]: TE[t - 1, k, 0] = add; TE[t - 1, k, 1] = dele
    for (t, add, dele) in tabs['neutral']: TN[t - 1, :, 0] = add; TN[t - 1, :, 1] = dele
    logs = {c: log_tables(c) for c in range(7)}
    exact = {0: {'kind': 'static'}, 1: {'kind': 'random'}, 2: {'kind': 'clustering'},
             3: {'kind': 'table', 'table': logs[3][0].tolist(), 'name': 'graphnet_surrogate'},
             4: {'kind': 'table', 'table': TE.tolist(), 'name': 'encouragement_exact'},
             5: {'kind': 'table', 'table': TN.tolist(), 'name': 'neutral_exact'}, 6: {'kind': 'maxconn'}}
    logsur = {c: {'kind': 'table', 'table': logs[c][0].tolist(), 'name': f'log_surrogate_{c}'} for c in range(7)}
    return exact, logsur, logs


SIM_GLOBALS = {}

def sim_setup():
    if SIM_GLOBALS: return SIM_GLOBALS
    exact, logsur, logs = planner_specs()
    accj = fit_acceptance(); w = np.array(accj['coef'])
    SIM_GLOBALS.update(exact=exact, logsur=logsur, logs=logs, accj=accj,
                       acc={'cell': w[:8].reshape(2, 2, 2), 'bk': w[8], 'bt': w[9]},
                       logit=fit_logit_surrogate(3),
                       A0={c: A[np.where(CONDI == c)[0], 0] for c in range(7)},
                       humpool={c: HUM[np.where(CONDI == c)[0]] for c in range(7)})
    return SIM_GLOBALS


def make_agent(m, vec, rng):
    if m == 'published':
        return S.Agent(None, None, 1, rng, published=True)
    model, K, _ = (SPECS.get(m) or SPECS_ALL[m])
    return S.Agent(model, vec, K, rng)


def summarise(out, extra):
    co = out['coop']
    return {**extra, 'coop_mean': np.nanmean(co, 0).tolist(), 'coop_final_sd': float(np.nanstd(co[:, -1])),
            'coop_final_mcse': float(np.nanstd(co[:, -1]) / np.sqrt(co.shape[0])),
            'density_mean': out['density'].mean(0).tolist(), 'assort_final': float(np.nanmean(out['assort'])),
            'degbias_final': float(np.nanmean(out['degbias'])), 'capital': float(out['capital'].mean()),
            'welfare': float(out['welfare'].mean()), 'n_rec': float(out['n_rec'].mean()), 'n_change': float(out['n_change'].mean()),
            'payC': np.nanmean(out['payC'], 0).tolist(), 'payD': np.nanmean(out['payD'], 0).tolist(),
            'f_prevD': np.nanmean(out['f_prevD'], 0).tolist(), 'kC': np.nanmean(out['kC'], 0).tolist(), 'kD': np.nanmean(out['kD'], 0).tolist()}


def run_sim(job):
    try:
        return _run_sim(job)
    except Exception:
        import traceback
        return {k: job.get(k) for k in ('model', 'cond', 'tag', 'variant', 'ko', 'rep')} | {'error': traceback.format_exc()[-1500:]}


def _run_sim(job):
    """job: dict(model, vec, cond, tag, variant, Ng, p_override)"""
    g_ = sim_setup()
    m, c, var = job['model'], job['cond'], job.get('variant', 'main')
    rng = np.random.default_rng(zlib.crc32(f"{m}|{c}|{job['tag']}|{var}|{job.get('rep', 0)}".encode()))
    ag = make_agent(m, job.get('vec'), rng)
    if job.get('p_override'):
        ag.p.update(job['p_override'])
    pspec = g_['logsur'][c] if var == 'log_surrogates' else (
        {'kind': 'logit', 'coef': g_['logit']} if (var == 'graphnet_logit' and c == 3) else g_['exact'][c])
    planner = S.make_planner(pspec)
    hp = None if var == 'no_dropout' else g_['humpool'][c]
    acc_emp = g_['logs'][c][2] if var == 'acc_empirical' else None
    out = S.simulate_closed_loop(ag, planner, g_['acc'], g_['A0'][c], job.get('Ng', 2000), rng, hum_pool=hp,
                                 cap_rule=(var != 'no_capital'), acc_emp=acc_emp)
    return summarise(out, {k: job[k] for k in ('model', 'cond', 'tag') if k in job} | {'variant': var, 'rep': job.get('rep', 0),
                                                                                         'ko': job.get('ko')})


SPECS_ALL = dict(SPECS)


def human_reference():
    ref = {}
    for c in range(7):
        gs = np.where(CONDI == c)[0]
        ch = PANEL['CHOICE'].astype(float); ch[~HUM] = np.nan
        grp = np.array([[np.nanmean(ch[g, t]) for t in range(15)] for g in gs])
        pooled = [float(np.nanmean(ch[gs, t])) for t in range(15)]
        dens = np.array([[A[g, t][IU].mean() for t in range(15)] for g in gs])
        Af = A[gs, 14]; af = ACT[gs, 14]
        assort = S.assortativity(Af.astype(int), af.astype(int)); kf = Af.sum(-1)
        db = np.array([kf[j][af[j] == 1].mean() - kf[j][af[j] == 0].mean() if 0 < af[j].sum() < 16 else np.nan for j in range(len(gs))])
        ref[CONDS[c]] = {'coop_group_mean': grp.mean(0).tolist(), 'coop_pooled': pooled, 'coop_groups': grp.tolist(),
                         'coop_final_group_sd': float(grp[:, -1].std(ddof=1)), 'n_groups': int(len(gs)),
                         'density': dens.mean(0).tolist(), 'density_groups': dens.tolist(),
                         'assort_final': float(np.nanmean(assort)), 'degbias_final': float(np.nanmean(db))}
    return ref


# ------------------------------------------------------------------ channel neutralisation helpers
CHANNELS = {'cc': ['bf', 'baf'], 'scale': ['gC', 'gD'], 'netfb': ['r0', 'r1'], 'rl': ['bpi'], 'persist': ['ba']}

def channel_terms(p, Xn):
    return {'cc': p['bf'] * Xn['f'] + p['baf'] * Xn['alag'] * Xn['f'], 'scale': p['gC'] * Xn['nC'] + p['gD'] * Xn['nD'],
            'netfb': p['r0'] * (1 - Xn['alag']) * Xn['dnC'] + p['r1'] * Xn['alag'] * Xn['dnC'],
            'rl': p['bpi'] * Xn['paylag'] * (2 * Xn['alag'] - 1), 'persist': p['ba'] * Xn['alag']}


def neutralised_params(vec, chans, estimand):
    """Remove the channels in `chans` from the full model and shift the intercept so that either the mean
    linear index ('index') or the mean predicted probability over observed decisions ('prob') is unchanged."""
    p = {k: float(v) for k, v in M.unpack('full', np.asarray(vec, float)).items()}
    m1 = F['m1'].astype(bool); Xn = {k: F[k][m1] for k in ['f', 'alag', 'nC', 'nD', 'dnC', 'paylag', 'tau', 'iso']}
    terms = channel_terms(p, Xn)
    removed = sum(terms[c] for c in chans) if chans else 0 * Xn['f']
    po = dict(p)
    for c in chans:
        for n in CHANNELS[c]: po[n] = 0.0
    if not chans:
        return {}, 0.0
    if estimand == 'index':
        shift = float(np.mean(removed))
    else:
        eta = p['b0'] + p['bt'] * Xn['tau'] + p['biso'] * Xn['iso'] + sum(terms.values())
        z, w = np.polynomial.hermite.hermgauss(40); z = z * np.sqrt(2); w = w / np.sqrt(np.pi); s = np.exp(p['ls'])
        def mp(e): return float((w[None] / (1 + np.exp(-(e[:, None] + s * z[None])))).sum(1).mean())
        target = mp(eta); e0 = eta - removed
        lo, hi = -10.0, 10.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if mp(e0 + mid) < target: lo = mid
            else: hi = mid
        shift = (lo + hi) / 2
    over = {n: 0.0 for c in chans for n in CHANNELS[c]}; over['shift'] = shift
    return over, shift


def lc_neutralised(vec, K, chans):
    """Probability-preserving channel removal for the latent-class model (class-specific shifts)."""
    p = {k: float(v) for k, v in M.unpack('lc|mcc_fs', np.asarray(vec, float), K).items()}
    m1 = F['m1'].astype(bool); Xn = {k: F[k][m1] for k in ['f', 'alag', 'nC', 'nD', 'tau', 'iso']}
    over = {}
    for c in range(K):
        eta = p[f'b0_{c}'] + p['bt'] * Xn['tau'] + p['biso'] * Xn['iso'] + p[f'ba_{c}'] * Xn['alag'] + p[f'bf_{c}'] * Xn['f'] + \
              p[f'baf_{c}'] * Xn['alag'] * Xn['f'] + p[f'gC_{c}'] * Xn['nC'] + p[f'gD_{c}'] * Xn['nD']
        rem = 0
        if 'cc' in chans: rem = rem + p[f'bf_{c}'] * Xn['f'] + p[f'baf_{c}'] * Xn['alag'] * Xn['f']; over[f'bf_{c}'] = 0.0; over[f'baf_{c}'] = 0.0
        if 'scale' in chans: rem = rem + p[f'gC_{c}'] * Xn['nC'] + p[f'gD_{c}'] * Xn['nD']; over[f'gC_{c}'] = 0.0; over[f'gD_{c}'] = 0.0
        tgt = np.mean(1 / (1 + np.exp(-eta))); e0 = eta - rem; lo, hi = -10, 10
        for _ in range(60):
            mid = (lo + hi) / 2
            if np.mean(1 / (1 + np.exp(-(e0 + mid)))) < tgt: lo = mid
            else: hi = mid
        over[f'b0_{c}'] = p[f'b0_{c}'] + (lo + hi) / 2
    return over


# ------------------------------------------------------------------ main
def main():
    stages = args.stages.split(',')
    log('participants', NP, 'decisions modelled', int(F['m'].sum()), 'procs', args.procs, 'quick', QUICK)
    if 'rep' in stages:
        stage_rep()
    if 'quad' in stages:
        qm = [m for m in ['null', 'selfish', 'bot', 'pub_lag', 'mcc_fs', 'mcc_net', 'fs', 'ewa', 'full'] if m in SPECS]
        save('quadrature', pmap(quad_task, qm)); log('quad done')
    if 'fit' in stages:
        res = pmap(safe_task, [(n, ALL, {'se': True, 'tag': 'full'}) for n in SPECS])
        save('fits_full', res)
        for r in res: log('full', r['name'], round(r.get('nll', np.nan), 2), r.get('error', '')[:200])
    full_fits = {r['name']: r for r in load('fits_full')} if os.path.exists(f'{OUT}/fits_full.json') else {}
    if 'loco' in stages:
        folds = {CONDS[c]: ([x for x in range(7) if x != c], [c]) for c in range(7)}
        folds['BASELINE->NEW'] = (BASELINE, [3, 4, 5, 6])
        tasks = [(n, idx_of(tr), {'test_idx': idx_of(te), 'tag': fn, 'v0': full_fits.get(n, {}).get('vec')})
                 for fn, (tr, te) in folds.items() for n in SPECS]
        res = pmap(safe_task, tasks); save('fits_loco', res); log('loco done', len(res), sum('error' in r for r in res))
    if 'inv' in stages:
        tasks = [(n, idx_of([c]), {'tag': CONDS[c], 'v0': full_fits.get(n, {}).get('vec')}) for n in INV for c in range(7)]
        cont = [n for n in INV if not n.startswith('lc')]
        for n in cont:
            mdl, K, st = SPECS[n]
            for pre in ('ci', 'ch'):
                tasks.append((f'{pre}:{n}', ALL, {'tag': pre, 'spec': (f'{pre}:{mdl}', K, 1)}))
        res = pmap(safe_task, tasks); save('fits_percond', res); log('inv done', len(res), sum('error' in r for r in res))
    if 'lrcal' in stages:
        R_ = 25 if not QUICK else 2
        tasks = []
        for n in [m for m in ['bot', 'mcc_fs', 'full'] if m in SPECS]:
            mdl, K, _ = SPECS[n]
            for r_ in range(R_):
                rng = np.random.default_rng(5000 + 31 * r_ + zlib.crc32(n.encode()) % 997)
                ag = S.Agent(mdl, full_fits[n]['vec'], K, rng)
                CH, AC, FE, PY = S.simulate_fixed(ag, A, HUM, rng)
                Fs = M.build_features(PANEL, ACT=AC, CHOICE=CH, FEAS=FE, PAYOWN=PY)
                v0 = full_fits[n]['vec']
                tasks.append((n, ALL, {'F': Fs, 'tag': f'{n}|{r_}|pooled', 'v0': v0}))
                for pre in ('ci', 'ch'):
                    tasks.append((n, ALL, {'F': Fs, 'tag': f'{n}|{r_}|{pre}', 'spec': (f'{pre}:{mdl}', K, 1)}))
                for c in range(7):
                    sel = np.where(Fs['cond'] == c)[0]
                    tasks.append((n, sel, {'F': Fs, 'tag': f'{n}|{r_}|c{c}', 'v0': v0}))
        res = pmap(safe_task, tasks)
        save('lr_calibration', [{k: r.get(k) for k in ['name', 'tag', 'nll', 'error']} for r in res]); log('lrcal done', len(res))
    if 'boot' in stages:
        rng = np.random.default_rng(2026); Bn = 200 if not QUICK else 3
        bm = [m for m in ['bot', 'mcc_fs', 'full', 'lc3'] if m in SPECS]
        gbc = [np.unique(F['group'][F['cond'] == c]) for c in range(7)]
        tasks = []
        for b in range(Bn):
            gs = np.concatenate([rng.choice(gc, len(gc), replace=True) for gc in gbc]); idx = idx_of(groups=gs)
            for n in bm:
                ex = {'tag': f'boot{b}', 'v0': full_fits[n]['vec']}
                if n.startswith('lc'): ex['starts'] = 4
                tasks.append((n, idx, ex))
        res = pmap(safe_task, tasks)
        save('fits_boot', [{k: r.get(k) for k in ['name', 'vec', 'names', 'tag', 'nll', 'error']} for r in res]); log('boot done', len(res))
    if 'rec' in stages:
        GEN = [g for g in ['null', 'cc', 'fs', 'bot', 'mcc', 'mcc_fs', 'mcc_nl', 'ewa', 'full', 'lc2', 'lc3'] if g in SPECS]
        reps = 20 if not QUICK else 1; tasks = []
        for gname in GEN:
            mdl, K, _ = SPECS[gname]
            for r_ in range(reps):
                rng = np.random.default_rng(1000 + 17 * r_ + zlib.crc32(gname.encode()) % 1000)
                ag = S.Agent(mdl, full_fits[gname]['vec'], K, rng)
                CH, AC, FE, PY = S.simulate_fixed(ag, A, HUM, rng)
                Fs = M.build_features(PANEL, ACT=AC, CHOICE=CH, FEAS=FE, PAYOWN=PY)
                for c in GEN:
                    st = {'lc2': 4, 'lc3': 4, 'ewa': 4}.get(c)
                    ex = {'F': Fs, 'tag': f'{gname}|{r_}', 'v0': full_fits[c]['vec']}
                    if st: ex['starts'] = st
                    tasks.append((c, ALL, ex))
        res = pmap(safe_task, tasks)
        save('fits_recovery', [{k: r.get(k) for k in ['name', 'vec', 'names', 'tag', 'nll', 'error']} for r in res]); log('rec done', len(res))
    if 'sim' in stages:
        g_ = sim_setup()
        save('acceptance_model', g_['accj'])
        save('planner_specs', {'exact': g_['exact'], 'graphnet_logit': g_['logit'].tolist(),
                               'log_tables': {CONDS[c]: v[0].tolist() for c, v in g_['logs'].items()},
                               'log_counts': {CONDS[c]: v[1].tolist() for c, v in g_['logs'].items()},
                               'empirical_change_given_rec': {CONDS[c]: v[2].tolist() for c, v in g_['logs'].items()},
                               'n_rec': {CONDS[c]: v[3].tolist() for c, v in g_['logs'].items()}})
        save('human_reference', human_reference())
        loco = load('fits_loco')
        base_fits = {r['name']: r for r in loco if r.get('tag') == 'BASELINE->NEW' and 'vec' in r}
        loco_fits = {(r['name'], r['tag']): r for r in loco if 'vec' in r}
        SIMM = [m for m in ['pub_contemp', 'pub_lag', 'bot_contemp', 'bot', 'selfish', 'cc', 'fs', 'mcc', 'mcc_fs', 'mcc_net', 'mcc_rl',
                            'mcc_nl', 'imit', 'mcc_imit', 'ewa', 'mcc_ewa', 'full', 'full-scale', 'full-netfb', 'full-rl', 'full-int',
                            'full-persist', 'full-history', 'lc2', 'lc3'] if m in SPECS]
        Ng = 2000 if not QUICK else 60
        jobs = [{'model': 'published', 'cond': c, 'tag': 'published', 'Ng': Ng} for c in range(7)]
        for m in SIMM:
            for c in range(7):
                if m in base_fits: jobs.append({'model': m, 'vec': base_fits[m]['vec'], 'cond': c, 'tag': 'baseline_trained', 'Ng': Ng})
                if (m, CONDS[c]) in loco_fits: jobs.append({'model': m, 'vec': loco_fits[(m, CONDS[c])]['vec'], 'cond': c, 'tag': 'loco', 'Ng': Ng})
                if m in full_fits: jobs.append({'model': m, 'vec': full_fits[m]['vec'], 'cond': c, 'tag': 'all_data', 'Ng': Ng})
        for var in ['no_dropout', 'no_capital', 'acc_empirical', 'log_surrogates', 'graphnet_logit']:
            for c in range(7):
                if var == 'graphnet_logit' and c != 3: continue
                jobs.append({'model': 'published', 'cond': c, 'tag': 'published', 'variant': var, 'Ng': Ng})
                for m in [x for x in ['pub_contemp', 'pub_lag', 'bot', 'full', 'lc3'] if x in SPECS]:
                    if m in base_fits: jobs.append({'model': m, 'vec': base_fits[m]['vec'], 'cond': c, 'tag': 'baseline_trained', 'variant': var, 'Ng': Ng})
                    if (m, CONDS[c]) in loco_fits: jobs.append({'model': m, 'vec': loco_fits[(m, CONDS[c])]['vec'], 'cond': c, 'tag': 'loco', 'variant': var, 'Ng': Ng})
        log('sim jobs', len(jobs))
        res = pmap(run_sim, jobs); save('sim_closed_loop', res); log('sim done', len(res))
    if 'ko' in stages:
        sim_setup()
        vec = full_fits['full']['vec']; jobs = []; Ng = 4000 if not QUICK else 60
        import itertools
        chs = list(CHANNELS)
        for est in ('index', 'prob'):
            subsets = [()] + [(c,) for c in chs] if est == 'index' else [s for r_ in range(len(chs) + 1) for s in itertools.combinations(chs, r_)]
            for sub in subsets:
                over, shift = neutralised_params(vec, list(sub), est)
                for c in range(7):
                    jobs.append({'model': 'full', 'vec': vec, 'cond': c, 'tag': f'ko_{est}', 'ko': '+'.join(sub) or 'none',
                                 'p_override': over, 'Ng': Ng})
        if 'lc3' in full_fits:
            for sub in [(), ('cc',), ('scale',), ('cc', 'scale')]:
                over = lc_neutralised(full_fits['lc3']['vec'], 3, sub) if sub else {}
                for c in range(7):
                    jobs.append({'model': 'lc3', 'vec': full_fits['lc3']['vec'], 'cond': c, 'tag': 'ko_lc3', 'ko': '+'.join(sub) or 'none',
                                 'p_override': over, 'Ng': Ng})
        log('ko jobs', len(jobs))
        res = pmap(run_sim, jobs); save('sim_knockout', res); log('ko done', len(res))
    if 'simboot' in stages:
        sim_setup(); boot = [r for r in load('fits_boot') if 'vec' in r]
        jobs = []
        for r in boot:
            if r['name'] in ('bot', 'full'):
                for c in range(7):
                    jobs.append({'model': r['name'], 'vec': r['vec'], 'cond': c, 'tag': 'boot_all_data', 'rep': int(r['tag'][4:]), 'Ng': 200})
            if r['name'] == 'full':
                for sub in [(), ('cc',), ('scale',)]:
                    over, _ = neutralised_params(r['vec'], list(sub), 'prob')
                    for c in (0, 3, 4, 6):
                        jobs.append({'model': 'full', 'vec': r['vec'], 'cond': c, 'tag': 'ko_boot', 'ko': '+'.join(sub) or 'none',
                                     'rep': int(r['tag'][4:]), 'p_override': over, 'Ng': 500})
        log('simboot jobs', len(jobs))
        res = pmap(run_sim, jobs); save('sim_boot', res); log('simboot done', len(res))
    log('ALL DONE')


if __name__ == '__main__':
    if args.worker:
        import pickle
        fname, tlist = pickle.load(open(args.worker[0], 'rb'))
        fn = globals()[fname]
        pickle.dump([fn(t) for t in tlist], open(args.worker[1], 'wb'))
    else:
        main()
