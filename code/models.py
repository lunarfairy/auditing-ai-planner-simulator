"""Behavioural models of cooperation decisions in the McKee et al. (2023) network game.

Every continuous-heterogeneity model has a round-1 sub-model  logit P(C) = g0 + g1*z_i  and, for t>=2,
    logit P(C) = b0 + bt*tau_t + s*z_i + b_iso*iso + motive(features; params),   z_i ~ N(0,1).
The disposition z_i is integrated out by pseudo-adaptive Gauss-Hermite quadrature (Rizopoulos 2012):
nodes are centred and scaled on each participant's posterior for z_i at a pilot estimate, then held
fixed during optimisation; centring is refreshed and the model refitted until the estimate is stable.
Accuracy is verified against non-adaptive rules with up to 480 nodes (stage 'quad').
Latent-class models replace z_i by a discrete class with class-specific coefficients (exact sums).

Decision sample: human decisions at which cooperation was feasible (capital >= c*k). The 204 human
decisions at which the game made cooperation unavailable are not free choices and are excluded.
Information set at round t: own previous choice and payoff, current neighbourhood size k_t, and the
previous-round executed actions of the current neighbours (n^C_t).  Same-round neighbour actions are
used only by the *_contemp replication variants.
"""
import os, math
import numpy as np, torch

torch.set_default_dtype(torch.float64)
B, Cc = 0.10, 0.05
COND_ORDER = ['Static network', 'Random rec.', 'Coop. clustering', 'GraphNet planner',
              'Encourag. planner', 'Neutral planner', 'Max. connectivity']


def default_panel_path():
    for p in ('panel.npz', os.path.join('data', 'panel.npz'),
              os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'panel.npz')):
        if os.path.exists(p):
            return p
    return 'panel.npz'


def load_panel(path=None):
    D = np.load(default_panel_path() if path is None else path)
    return {k: D[k] for k in D.files}


def build_features(P, ACT=None, CHOICE=None, FEAS=None, PAYOWN=None, HUM=None):
    """Return dict of (Np,T) arrays, one row per participant (group,node) with >=1 human decision.
    Optional overrides are used for synthetic data (recovery, parametric bootstrap)."""
    A = P['A'].astype(np.int64)
    ACT = (P['ACT'] if ACT is None else ACT).astype(np.int64)
    CHOICE = (P['CHOICE'] if CHOICE is None else CHOICE).astype(np.int64)
    FEAS = P['FEAS'] if FEAS is None else FEAS
    HUM = P['HUM'] if HUM is None else HUM
    synthetic = PAYOWN is not None
    if PAYOWN is None:       # participants' own recorded payoffs; edge-log payoffs for imitation bots
        PAYOWN = np.where(np.isfinite(P['PAYREC']), P['PAYREC'], P['PAY'])
    G, T, N, _ = A.shape
    deg = A.sum(-1)
    nsame = np.einsum('gtij,gtj->gti', A, ACT)
    nobs = np.zeros_like(nsame); nobs[:, 1:] = np.einsum('gtij,gtj->gti', A[:, 1:], ACT[:, :-1])
    PAYALL = PAYOWN
    # payoff-biased imitation signal: mean previous-round payoff of cooperators minus defectors among
    # the focal player and the neighbours it had in the previous round (assumes payoffs were visible)
    dimit = np.zeros((G, T, N)); has = np.zeros((G, T, N))
    for t in range(1, T):
        Ap = A[:, t - 1] + np.eye(N, dtype=np.int64)[None]
        ap = ACT[:, t - 1]; pp = PAYALL[:, t - 1]
        nCc = np.einsum('gij,gj->gi', Ap, ap); nDd = np.einsum('gij,gj->gi', Ap, 1 - ap)
        sC = np.einsum('gij,gj->gi', Ap, ap * pp); sD = np.einsum('gij,gj->gi', Ap, (1 - ap) * pp)
        ok = (nCc > 0) & (nDd > 0)
        dimit[:, t] = np.where(ok, sC / np.maximum(nCc, 1) - sD / np.maximum(nDd, 1), 0.0); has[:, t] = ok
    rows = [(g, i) for g in range(G) for i in range(N) if HUM[g, :, i].any()]
    gi = np.array(rows); g, i = gi[:, 0], gi[:, 1]
    F = {}
    F['y'] = np.clip(CHOICE[g, :, i], 0, 1).astype(float)
    F['m'] = (HUM[g, :, i] & FEAS[g, :, i]).astype(float)
    F['hum'] = HUM[g, :, i].astype(float)
    F['k'] = deg[g, :, i].astype(float)
    F['nC'] = nobs[g, :, i].astype(float)
    F['nD'] = F['k'] - F['nC']
    F['f'] = np.where(F['k'] > 0, F['nC'] / np.maximum(F['k'], 1), 0.0)
    F['iso'] = (F['k'] == 0).astype(float)
    own = np.clip(CHOICE[g, :, i], 0, 1).astype(float)
    alag = np.zeros_like(own); alag[:, 1:] = own[:, :-1]; F['alag'] = alag
    nexp = np.zeros_like(F['k']); nexp[:, 1:] = nsame[g, :-1, i]
    F['dnC'] = np.where(np.arange(T)[None] > 0, F['nC'] - nexp, 0.0)
    paylag = np.zeros_like(F['k']); paylag[:, 1:] = PAYOWN[g, :-1, i]; F['paylag'] = np.nan_to_num(paylag)
    F['piC'] = B * nsame[g, :, i] - Cc * deg[g, :, i]
    F['piD'] = B * nsame[g, :, i].astype(float)
    F['nC_same'] = nsame[g, :, i].astype(float)
    F['f_same'] = np.where(F['k'] > 0, F['nC_same'] / np.maximum(F['k'], 1), 0.0)
    F['dimit'] = dimit[g, :, i]; F['himit'] = has[g, :, i]
    F['tau'] = np.tile(np.arange(T) / (T - 1), (len(rows), 1))
    F['cond'] = P['CONDI'][g].astype(int)
    F['group'] = g; F['node'] = i
    F['m0'] = F['m'].copy(); F['m0'][:, 1:] = 0
    F['m1'] = F['m'].copy(); F['m1'][:, 0] = 0
    return F


def subset(F, idx):
    n = F['y'].shape[0]
    return {k: (v[idx] if isinstance(v, np.ndarray) and v.shape[:1] == (n,) else v) for k, v in F.items()}


def to_torch(F):
    return {k: torch.as_tensor(np.asarray(v, float)) for k, v in F.items() if isinstance(v, np.ndarray)}


# ---------------------------------------------------------------- motive specifications
def _mcc(p, X):
    return p['ba'] * X['alag'] + p['bf'] * X['f'] + p['baf'] * X['alag'] * X['f']


def _full_terms(p, X):
    return {'persist': p['ba'] * X['alag'], 'share': p['bf'] * X['f'], 'int': p['baf'] * X['alag'] * X['f'],
            'scale': p['gC'] * X['nC'] + p['gD'] * X['nD'],
            'netfb': p['r0'] * (1 - X['alag']) * X['dnC'] + p['r1'] * X['alag'] * X['dnC'],
            'rl': p['bpi'] * X['paylag'] * (2 * X['alag'] - 1)}


FULL_PARAMS = {'persist': ['ba'], 'share': ['bf'], 'int': ['baf'], 'scale': ['gC', 'gD'], 'netfb': ['r0', 'r1'], 'rl': ['bpi']}


def _full_minus(drop):
    names = [n for k, v in FULL_PARAMS.items() if k not in drop for n in v]
    def f(p, X):
        tt = _full_terms({**{n: 0.0 for v in FULL_PARAMS.values() for n in v}, **p}, X)
        return sum(v for k, v in tt.items() if k not in drop)
    return names, f


MOTIVES = {
    'null':     ([], lambda p, X: 0.0),
    'selfish':  (['bk'], lambda p, X: p['bk'] * X['k']),
    'cc':       (['bf'], lambda p, X: p['bf'] * X['f']),
    'fs':       (['gC', 'gD'], lambda p, X: p['gC'] * X['nC'] + p['gD'] * X['nD']),
    'bot':      (['b1', 'b2', 'b3'], lambda p, X: p['b1'] * X['k'] + p['b2'] * X['nC'] + p['b3'] * X['f']),
    'bot_contemp': (['b1', 'b2', 'b3'], lambda p, X: p['b1'] * X['k'] + p['b2'] * X['nC_same'] + p['b3'] * X['f_same']),
    'mcc':      (['ba', 'bf', 'baf'], _mcc),
    'mcc_fs':   (['ba', 'bf', 'baf', 'gC', 'gD'], lambda p, X: _mcc(p, X) + p['gC'] * X['nC'] + p['gD'] * X['nD']),
    'mcc_net':  (['ba', 'bf', 'baf', 'r0', 'r1'],
                 lambda p, X: _mcc(p, X) + p['r0'] * (1 - X['alag']) * X['dnC'] + p['r1'] * X['alag'] * X['dnC']),
    'mcc_nl':   (['ba', 'bf', 'baf', 'bu', 'bz'],
                 lambda p, X: _mcc(p, X) + p['bu'] * (X['f'] == 1) * (1 - X['iso']) + p['bz'] * (X['f'] == 0) * (1 - X['iso'])),
    'mcc_rl':   (['ba', 'bf', 'baf', 'bpi'], lambda p, X: _mcc(p, X) + p['bpi'] * X['paylag'] * (2 * X['alag'] - 1)),
    'imit':     (['bI', 'bIh'], lambda p, X: p['bI'] * X['dimit'] + p['bIh'] * X['himit']),
    'mcc_imit': (['ba', 'bf', 'baf', 'bI', 'bIh'], lambda p, X: _mcc(p, X) + p['bI'] * X['dimit'] + p['bIh'] * X['himit']),
    'full':     _full_minus(()),
}
for _d in ['scale', 'netfb', 'rl', 'int', 'persist']:
    MOTIVES[f'full-{_d}'] = _full_minus((_d,))
MOTIVES['full-history'] = _full_minus(('persist', 'int', 'netfb', 'rl'))
EWA_EXTRA = ['phi_u', 'delta_u', 'lam']
BASE = ['g0', 'g1', 'b0', 'bt', 'ls', 'biso']
CI_FREE = ('g0', 'b0', 'bt')                         # 'ci:'  condition-specific levels
CH_FREE = ('g0', 'g1', 'b0', 'bt', 'ls', 'biso')     # 'ch:'  + condition-specific heterogeneity/isolation


def _strip(model):
    """Return (prefixes, base model)."""
    pre = []
    while ':' in model and model.split(':')[0] in ('ci', 'ch', 'nt'):
        pre.append(model.split(':')[0]); model = model.split(':', 1)[1]
    return pre, model


def base_names(m):
    if m == 'ewa':
        return BASE + EWA_EXTRA
    if m == 'mcc_ewa':
        return BASE + ['ba', 'bf', 'baf'] + EWA_EXTRA
    return BASE + MOTIVES[m][0]


def param_names(model, K=1):
    pre, m = _strip(model)
    if m.startswith('lc'):
        base = m.split('|')[1] if '|' in m else 'mcc_fs'
        mot = MOTIVES[base][0]
        names = []
        for c in range(K):
            names += [f'g0_{c}', f'b0_{c}'] + [f'{n}_{c}' for n in mot]
        return names + ['bt', 'biso'] + [f'w_{c}' for c in range(1, K)]
    names = base_names(m)
    if 'nt' in pre:                          # published functional form: no trend, no isolation term
        names = [n for n in names if n not in ('bt', 'biso')]
    free = CH_FREE if 'ch' in pre else CI_FREE if 'ci' in pre else ()
    out = []
    for n in names:
        out += [f'{n}@{c}' for c in range(7)] if n in free else [n]
    return out


def unpack(model, vec, K=1, X=None):
    names = param_names(model, K)
    p = {n: vec[j] for j, n in enumerate(names)}
    pre, m = _strip(model)
    if 'nt' in pre:
        p['bt'] = 0.0 * vec[0]; p['biso'] = 0.0 * vec[0]
    free = CH_FREE if 'ch' in pre else CI_FREE if 'ci' in pre else ()
    if free:
        cond = X['cond'].long() if torch.is_tensor(X['cond']) else torch.as_tensor(X['cond']).long()
        for n in free:
            if f'{n}@0' in p:
                v = torch.stack([torch.as_tensor(p[f'{n}@{c}']) for c in range(7)])
                p[n] = v[cond][:, None]
    return p


def ewa_attr_diff(p, X):
    """EWA (Camerer & Ho 1999) with N(t)=phi*N(t-1)+1, zero initial attractions; delta = forgone weight."""
    phi = torch.sigmoid(p['phi_u']); delta = torch.sigmoid(p['delta_u'])
    y, piC, piD = X['y'], X['piC'], X['piD']
    Np, T = y.shape
    AC = torch.zeros(Np); AD = torch.zeros(Np); Nexp = torch.ones(Np); out = [torch.zeros(Np)]
    for t in range(T - 1):
        Nn = phi * Nexp + 1
        wC = delta + (1 - delta) * y[:, t]; wD = delta + (1 - delta) * (1 - y[:, t])
        AC = (phi * Nexp * AC + wC * piC[:, t]) / Nn; AD = (phi * Nexp * AD + wD * piD[:, t]) / Nn
        Nexp = Nn; out.append(AC - AD)
    return torch.stack(out, 1)


class GH:
    """Non-adaptive Gauss-Hermite rule for z~N(0,1): nodes (1,Q), log-weights (1,Q)."""
    def __init__(self, Q=30):
        z, w = np.polynomial.hermite.hermgauss(Q)
        self.Q = Q; self.adaptive = False
        self.x = torch.as_tensor(z * math.sqrt(2))[None]; self.lw = torch.as_tensor(np.log(w / math.sqrt(math.pi)))[None]


class AGH:
    """Pseudo-adaptive rule: participant-specific nodes mu_i + sqrt(2) s_i u_k with weights
    w_k exp(u_k^2) sqrt(2) s_i phi(node)."""
    def __init__(self, mu, sd, Q=20):
        u, w = np.polynomial.hermite.hermgauss(Q)
        mu = np.asarray(mu, float)[:, None]; sd = np.maximum(np.asarray(sd, float), 0.05)[:, None]
        z = mu + math.sqrt(2) * sd * u[None]
        lw = np.log(w)[None] + u[None] ** 2 + np.log(math.sqrt(2) * sd) - 0.5 * z ** 2 - 0.5 * math.log(2 * math.pi)
        self.Q = Q; self.adaptive = True; self.x = torch.as_tensor(z); self.lw = torch.as_tensor(lw)


def _lbern(y, eta):
    return y * torch.nn.functional.logsigmoid(eta) + (1 - y) * torch.nn.functional.logsigmoid(-eta)


def _motive(m, p, X):
    if m == 'ewa':
        mot = p['lam'] * ewa_attr_diff(p, X)
    elif m == 'mcc_ewa':
        mot = _mcc(p, X) + p['lam'] * ewa_attr_diff(p, X)
    else:
        mot = MOTIVES[m][1](p, X)
    if not torch.is_tensor(mot):
        mot = mot * torch.ones_like(X['y'])
    return mot


def _lc_parts(m, p, X, K):
    base = m.split('|')[1] if '|' in m else 'mcc_fs'
    mot_names, mot = MOTIVES[base]
    etas = []
    for c in range(K):
        pc = {n: p[f'{n}_{c}'] for n in mot_names}
        e1 = p[f'b0_{c}'] + p['bt'] * X['tau'] + p['biso'] * X['iso'] + mot(pc, X)
        if not torch.is_tensor(e1):
            e1 = e1 * torch.ones_like(X['y'])
        e1 = e1.clone(); e1[:, 0] = p[f'g0_{c}']
        etas.append(e1)
    logits = torch.cat([torch.zeros(1), torch.stack([p[f'w_{c}'] for c in range(1, K)])]) if K > 1 else torch.zeros(1)
    return torch.stack(etas, -1), torch.log_softmax(logits, 0)[None]


def eta_nodes(model, vec, X, gh, K=1):
    """Linear predictor for every decision and node/class (Np,T,Q) and log prior weights (Np|1,Q)."""
    p = unpack(model, vec, K, X)
    pre, m = _strip(model)
    if m.startswith('lc'):
        return _lc_parts(m, p, X, K)
    s = torch.exp(p['ls']) if not (torch.is_tensor(p['ls']) and p['ls'].dim() == 2) else torch.exp(p['ls'])
    th = gh.x[:, None, :]
    eta = (p['b0'] + p['bt'] * X['tau'] + p['biso'] * X['iso'] + _motive(m, p, X))[..., None] + (s[..., None] if torch.is_tensor(s) and s.dim() == 2 else s) * th
    g0 = p['g0']; g1 = p['g1']
    eta0 = g0 + g1 * gh.x
    if eta0.shape[0] == 1:
        eta0 = eta0.expand(eta.shape[0], -1)
    eta = torch.cat([eta0[:, None, :], eta[:, 1:, :]], 1)
    return eta, gh.lw


def player_loglik(model, vec, X, gh, K=1):
    eta, lprior = eta_nodes(model, vec, X, gh, K)
    ll = (X['m'][..., None] * _lbern(X['y'][..., None], eta)).sum(1)
    return torch.logsumexp(ll + lprior, 1)


def posterior_moments(model, vec, X, Qgrid=200):
    """Posterior mean and sd of z_i for every participant (non-adaptive grid)."""
    gh = GH(Qgrid)
    with torch.no_grad():
        eta, lw = eta_nodes(model, vec, X, gh)
        ll = (X['m'][..., None] * _lbern(X['y'][..., None], eta)).sum(1) + lw
        w = torch.softmax(ll, 1); z = gh.x
        mu = (w * z).sum(1); sd = torch.sqrt(torch.clamp((w * z ** 2).sum(1) - mu ** 2, min=1e-6))
    return mu.numpy(), sd.numpy()


def adapt(model, vec, X, Q=40):
    mu, sd = posterior_moments(model, torch.as_tensor(np.asarray(vec, float)), X)
    return AGH(mu, sd, Q)


def is_lc(model):
    return _strip(model)[1].startswith('lc')


def init_vec(model, K=1, rng=None, jitter=0.0):
    names = param_names(model, K)
    d = {'g0': 1.5, 'g1': 1.0, 'b0': 0.0, 'bt': 0.0, 'ls': 0.3, 'biso': 0.0, 'phi_u': 1.0, 'delta_u': 0.0, 'lam': 1.0}
    v = np.array([d.get(n.split('@')[0], 0.0) for n in names], float)
    for j, n in enumerate(names):
        if n.startswith('g0_'): v[j] = 1.5
        if n.startswith('b0_'): v[j] = -2.0 + 4.0 * int(n.split('_')[1]) / max(K - 1, 1)
    if rng is not None and jitter > 0:
        v = v + jitter * rng.standard_normal(len(v))
    return v


def iso_penalty(model, v, K=1):
    names = param_names(model, K)
    js = [j for j, n in enumerate(names) if n.split('@')[0] == 'biso']
    return sum(0.5 * (v[j] / 3.0) ** 2 for j in js) if js else 0.0 * v[0]


def _optimise(model, X, gh, K, init, maxiter):
    v = torch.tensor(init, requires_grad=True)
    opt = torch.optim.LBFGS([v], lr=1, max_iter=maxiter, tolerance_grad=1e-9, tolerance_change=1e-12,
                            history_size=50, line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        nll = -player_loglik(model, v, X, gh, K).sum() + iso_penalty(model, v, K)
        nll.backward(); return nll
    for _ in range(6):
        opt.step(closure)
    return v.detach().clone()


def objective_and_grad(model, vec, X, gh, K=1):
    v = torch.tensor(np.asarray(vec, float), requires_grad=True)
    nll = -player_loglik(model, v, X, gh, K).sum() + iso_penalty(model, v, K)
    nll.backward()
    return float(nll.detach()), v.grad.numpy().copy()


def fit(model, X, K=1, starts=1, seed=0, maxiter=400, v0=None, Q=40, n_adapt=3):
    """Penalised ML (N(0,3^2) prior on the isolation coefficient only). Reported 'nll' is the
    unpenalised data negative log-likelihood at the estimate, evaluated with a freshly centred rule."""
    rng = np.random.default_rng(seed)
    lc = is_lc(model)
    best = None; last_err = ''; diag = []
    for s in range(starts):
        init = np.asarray(v0, float) if (s == 0 and v0 is not None) else init_vec(model, K, rng, 0.0 if s == 0 else 0.8)
        try:
            if lc:
                vec = _optimise(model, X, GH(1), K, init, maxiter); gh = GH(1)
            else:
                vec = _optimise(model, X, GH(30), K, init, maxiter)
                for _ in range(n_adapt):
                    gh = adapt(model, vec, X, Q)
                    vec = _optimise(model, X, gh, K, vec.numpy(), maxiter)
                gh = adapt(model, vec, X, Q)
            with torch.no_grad():
                nll = float(-player_loglik(model, vec, X, gh, K).sum())
        except Exception:
            import traceback; last_err = traceback.format_exc(); continue
        diag.append(nll)
        if np.isfinite(nll) and (best is None or nll < best[0]):
            best = (nll, vec, gh)
    if best is None:
        raise RuntimeError(f'all starts failed for {model}: ' + last_err)
    pen_obj, grad = objective_and_grad(model, best[1].numpy(), X, best[2], K)
    return {'nll': best[0], 'vec': best[1], 'names': param_names(model, K), 'k': len(best[1]),
            'gh': best[2], 'start_nlls': diag, 'grad_max': float(np.abs(grad).max()), 'pen_obj': pen_obj}


def hessian_se(model, vec, X, gh, K=1):
    f = lambda v: -player_loglik(model, v, X, gh, K).sum() + iso_penalty(model, v, K)
    H = torch.autograd.functional.hessian(f, vec)
    try:
        cov = torch.linalg.inv(H)
        return torch.sqrt(torch.clamp(torch.diag(cov), min=0)).numpy()
    except Exception:
        return np.full(len(vec), np.nan)


def test_loglik(model, vec, X, K=1, Q=40):
    """Held-out participant log-likelihood under fixed parameters (rule centred on the test data)."""
    with torch.no_grad():
        gh = GH(1) if is_lc(model) else adapt(model, vec, X, Q)
        return player_loglik(model, vec, X, gh, K).numpy()


def prequential(model, vec, X, K=1, Q=200):
    """One-step-ahead predictive P(C) for each decision, conditioning the latent disposition/class on
    the participant's earlier decisions only (non-adaptive Q=200 rule; no use of future data)."""
    with torch.no_grad():
        gh = GH(1) if is_lc(model) else GH(Q)
        eta, lprior = eta_nodes(model, vec, X, gh, K)
        Np, T, Qn = eta.shape
        post = lprior.expand(Np, -1).clone(); out = torch.zeros(Np, T)
        for t in range(T):
            w = torch.softmax(post, 1)
            out[:, t] = (w * torch.sigmoid(eta[:, t])).sum(1)
            post = post + X['m'][:, t:t + 1] * _lbern(X['y'][:, t:t + 1], eta[:, t])
        return out.numpy()
