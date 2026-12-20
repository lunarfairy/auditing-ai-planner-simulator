"""Closed-loop and fixed-network simulators for the cooperative network game.

Game rules follow McKee et al. (2023) SI sections A-B: n=16, T=15, b=0.10, c=0.05, initial capital 1.00,
and cooperation is available only if c*k <= capital (SI eq. 2). Players who dropped out are replaced by
imitation bots (SI section C): a bot cooperates with probability equal to the previous-round cooperation
rate of the humans in its group and accepts recommendations at the previous-round human acceptance rate.

Planners: the five rule-based planners are implemented exactly from their published definitions
(SI D1 and G1, Supplementary Tables 7-10); GraphNet is represented by surrogates estimated from its logs.
"""
import numpy as np
from models import MOTIVES, unpack, _mcc, _strip

B, Cc = 0.10, 0.05
N, T = 16, 15
IU = np.triu_indices(N, 1)
NPAIR = len(IU[0])


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def edge_type(a):
    ai, aj = a[:, IU[0]], a[:, IU[1]]
    return np.where((ai == 1) & (aj == 1), 0, np.where((ai == 0) & (aj == 0), 2, 1))


# ------------------------------------------------------------------ planners
class Planner:
    name = 'base'
    def reset(self, Ng, rng): pass
    def recommend(self, t, A, a, rng):   # -> bool (Ng, NPAIR): recommend toggling the pair's status
        raise NotImplementedError


class StaticPlanner(Planner):
    name = 'static'
    def recommend(self, t, A, a, rng):
        return np.zeros((A.shape[0], NPAIR), bool)


class RandomPlanner(Planner):
    """SI D1: recommend changing each edge with probability 0.3."""
    name = 'random'
    def recommend(self, t, A, a, rng):
        return rng.random((A.shape[0], NPAIR)) < 0.3


class MaxConnPlanner(Planner):
    """SI G1: recommend every absent tie; never recommend deletion."""
    name = 'maxconn'
    def recommend(self, t, A, a, rng):
        return A[:, IU[0], IU[1]] == 0


class TablePlanner(Planner):
    """P(recommend | round, edge type of the endpoints' round-t actions, status); table (14, 3, 2)."""
    def __init__(self, table, name='table'):
        self.P = np.asarray(table, float); self.name = name
    def recommend(self, t, A, a, rng):
        typ = edge_type(a); st = A[:, IU[0], IU[1]]
        return rng.random(typ.shape) < self.P[t][typ, st]


class LogitPlanner(Planner):
    """Richer GraphNet surrogate: separate logistic models for each (type, status) cell with
    covariates [1, tau, k_min/15, k_max/15] of the two endpoints' current degrees."""
    def __init__(self, coef, name='graphnet_logit'):
        self.W = np.asarray(coef, float); self.name = name   # (3, 2, 4)
    def recommend(self, t, A, a, rng):
        typ = edge_type(a); st = A[:, IU[0], IU[1]]; k = A.sum(-1)
        ki, kj = k[:, IU[0]], k[:, IU[1]]
        Z = np.stack([np.ones_like(ki, float), np.full(ki.shape, t / (T - 1)), np.minimum(ki, kj) / 15, np.maximum(ki, kj) / 15], -1)
        w = self.W[typ, st]
        return rng.random(typ.shape) < sig((Z * w).sum(-1))


class ClusteringPlanner(Planner):
    """SI D1 (after Shirado & Christakis 2020): five random focal players; for each focal player, if it
    cooperated and had a defecting neighbour, recommend cutting one random defecting neighbour; if it
    cooperated with no defecting neighbour, recommend linking to one random unlinked cooperator; if it
    defected, a random non-focal cooperator replaces it as focal player next round. In addition 5% of
    all pairs (6 of 120) are chosen at random and recommended to change."""
    name = 'clustering'
    def reset(self, Ng, rng):
        self.focal = np.array([rng.choice(N, 5, replace=False) for _ in range(Ng)])
        self.pid = -np.ones((N, N), int); self.pid[IU] = np.arange(NPAIR); self.pid[IU[1], IU[0]] = np.arange(NPAIR)
    def recommend(self, t, A, a, rng):
        Ng = A.shape[0]; rec = np.zeros((Ng, NPAIR), bool)
        for g in range(Ng):
            newf = []
            for f in self.focal[g]:
                if a[g, f] == 1:
                    nb = np.where(A[g, f] == 1)[0]; dn = nb[a[g, nb] == 0]
                    if len(dn):
                        rec[g, self.pid[f, rng.choice(dn)]] = True
                    else:
                        cand = np.where((A[g, f] == 0) & (a[g] == 1) & (np.arange(N) != f))[0]
                        if len(cand):
                            rec[g, self.pid[f, rng.choice(cand)]] = True
                    newf.append(f)
                else:
                    cand = [j for j in np.where(a[g] == 1)[0] if j not in self.focal[g] and j not in newf]
                    newf.append(rng.choice(cand) if cand else f)
            self.focal[g] = np.array(newf)
            rec[g, rng.choice(NPAIR, 6, replace=False)] = True
        return rec


def make_planner(spec):
    kind = spec['kind']
    if kind == 'static': return StaticPlanner()
    if kind == 'random': return RandomPlanner()
    if kind == 'maxconn': return MaxConnPlanner()
    if kind == 'clustering': return ClusteringPlanner()
    if kind == 'table': return TablePlanner(spec['table'], spec.get('name', 'table'))
    if kind == 'logit': return LogitPlanner(spec['coef'], spec.get('name', 'graphnet_logit'))
    raise ValueError(kind)


# ------------------------------------------------------------------ behavioural agent
class Agent:
    """Vectorised policy over (Ng, N) nodes for one fitted model; 'published' = McKee et al. SI Table 3."""
    def __init__(self, model, vec, K=1, rng=None, published=False):
        self.model, self.K, self.published = model, K, published
        self.base = _strip(model)[1] if model else None
        if self.base == 'bot_contemp':
            # same-round inputs are unobservable when choices are made; as in the original training
            # environment, the fitted coefficients are applied to previous-round neighbour choices
            self.base = 'bot'
        self.p = {k: float(v) for k, v in unpack(model, np.asarray(vec, float), K).items()} if not published else None
        self.rng = rng

    def reset(self, Ng):
        r = self.rng
        if self.published:
            self.theta = r.normal(-0.304, 2.410, (Ng, N))
        elif self.base.startswith('lc'):
            logits = np.r_[0.0, [self.p[f'w_{c}'] for c in range(1, self.K)]]
            pi = np.exp(logits - logits.max()); pi /= pi.sum()
            self.cls = r.choice(self.K, size=(Ng, N), p=pi)
        else:
            self.theta = r.standard_normal((Ng, N))
        self.AC = np.zeros((Ng, N)); self.AD = np.zeros((Ng, N)); self.Nexp = np.ones((Ng, N))

    def prob(self, t, X):
        if self.published:
            if t == 0:
                return sig(1.807 + 0.818 * self.theta)
            return sig(-0.010 - 0.193 * X['k'] + 0.370 * X['nC'] + 1.521 * X['f'] + self.theta)
        p = self.p
        if self.base.startswith('lc'):
            base = self.base.split('|')[1] if '|' in self.base else 'mcc_fs'
            names, mot = MOTIVES[base]
            eta = np.zeros_like(X['k'])
            for c in range(self.K):
                pc = {n: p[f'{n}_{c}'] for n in names}
                e = p[f'g0_{c}'] + 0 * X['k'] if t == 0 else p[f'b0_{c}'] + p['bt'] * X['tau'] + p['biso'] * X['iso'] + mot(pc, X)
                eta = np.where(self.cls == c, e, eta)
            return sig(eta)
        if t == 0:
            return sig(p['g0'] + p['g1'] * self.theta)
        if self.base == 'ewa':
            mot = p['lam'] * (self.AC - self.AD)
        elif self.base == 'mcc_ewa':
            mot = _mcc(p, X) + p['lam'] * (self.AC - self.AD)
        else:
            mot = MOTIVES[self.base][1](p, X)
        return sig(p['b0'] + p['bt'] * X['tau'] + p['biso'] * X['iso'] + mot + p.get('shift', 0.0) + np.exp(p['ls']) * self.theta)

    def learn(self, a, piC, piD):
        if self.published or self.base not in ('ewa', 'mcc_ewa'):
            return
        phi = sig(self.p['phi_u']); delta = sig(self.p['delta_u'])
        Nn = phi * self.Nexp + 1
        wC = delta + (1 - delta) * a; wD = delta + (1 - delta) * (1 - a)
        self.AC = (phi * self.Nexp * self.AC + wC * piC) / Nn; self.AD = (phi * self.Nexp * self.AD + wD * piD) / Nn
        self.Nexp = Nn


def node_features(t, A, a_prev, c_prev, nsame_prev, pay_prev, P_prev=None, A_prev=None):
    """Information available at round t: k_t, previous-round executed actions of current neighbours,
    own previous choice and payoff, and the imitation signal."""
    k = A.sum(-1).astype(float)
    X = {'k': k, 'tau': np.full_like(k, t / (T - 1)), 'iso': (k == 0).astype(float)}
    if t > 0:
        nC = np.einsum('gij,gj->gi', A, a_prev).astype(float)
        X.update(nC=nC, nD=k - nC, f=np.where(k > 0, nC / np.maximum(k, 1), 0.0), alag=c_prev.astype(float),
                 dnC=nC - nsame_prev, paylag=pay_prev)
        Ap = A_prev + np.eye(N, dtype=A_prev.dtype)[None]
        nCc = np.einsum('gij,gj->gi', Ap, a_prev); nDd = np.einsum('gij,gj->gi', Ap, 1 - a_prev)
        sC = np.einsum('gij,gj->gi', Ap, a_prev * pay_prev); sD = np.einsum('gij,gj->gi', Ap, (1 - a_prev) * pay_prev)
        ok = (nCc > 0) & (nDd > 0)
        X['dimit'] = np.where(ok, sC / np.maximum(nCc, 1) - sD / np.maximum(nDd, 1), 0.0); X['himit'] = ok.astype(float)
    return X


def _step_actions(agent, t, X, A, cap, hum, rng, a_prev, cap_rule=True):
    """Draw choices; bots imitate the previous-round human cooperation rate; infeasible -> defect."""
    Ng = A.shape[0]
    p = agent.prob(t, X)
    if t == 0:
        pbot = np.full(Ng, 0.5)
    else:
        hp = hum.astype(float)
        pbot = np.where(hp.sum(1) > 0, (a_prev * hp).sum(1) / np.maximum(hp.sum(1), 1), 0.5)
    p = np.where(hum, p, pbot[:, None])
    choice = (rng.random((Ng, N)) < p).astype(np.int64)
    k = A.sum(-1)
    feas = (cap + 1e-9 >= Cc * k) if cap_rule else np.ones_like(choice, bool)
    return choice, choice * feas, feas


def simulate_fixed(agent, A_seq, HUMseq, rng, cap_rule=True):
    """Simulate all nodes on a fixed observed network sequence (G,T,N,N), with the observed human mask.
    Returns synthetic CHOICE, ACT, FEAS and own PAY arrays (G,T,N)."""
    G = A_seq.shape[0]; agent.reset(G)
    CH = np.zeros((G, T, N), np.int8); AC = np.zeros((G, T, N), np.int8); FE = np.ones((G, T, N), bool); PY = np.zeros((G, T, N))
    cap = np.ones((G, N)); a_prev = c_prev = nsame_prev = pay_prev = Aprev = None
    for t in range(T):
        A = A_seq[:, t].astype(np.int64)
        X = node_features(t, A, a_prev, c_prev, nsame_prev, pay_prev, A_prev=Aprev)
        hum = HUMseq[:, t] if t == 0 else HUMseq[:, t]
        ch, a, feas = _step_actions(agent, t, X, A, cap, hum, rng, a_prev, cap_rule)
        nsame = np.einsum('gij,gj->gi', A, a).astype(float); k = A.sum(-1)
        piC = B * nsame - Cc * k; piD = B * nsame; pay = np.where(a == 1, piC, piD)
        agent.learn(ch, piC, piD); cap = cap + pay
        CH[:, t], AC[:, t], FE[:, t], PY[:, t] = ch, a, feas, pay
        a_prev, c_prev, nsame_prev, pay_prev, Aprev = a, ch, nsame, pay, A
    return CH, AC, FE, PY


def assortativity(A, a):
    Ng = A.shape[0]; out = np.full(Ng, np.nan)
    for g in range(Ng):
        Ag = A[g]; ag = a[g]; m = Ag.sum() / 2
        if m == 0: continue
        e = np.zeros((2, 2))
        for x in (0, 1):
            for y in (0, 1):
                e[x, y] = (Ag * np.outer(ag == x, ag == y)).sum() / (2 * m)
        aa = e.sum(1); tr = np.trace(e); s = (aa ** 2).sum()
        if abs(1 - s) > 1e-12:
            out[g] = (tr - s) / (1 - s)
    return out


def simulate_closed_loop(agent, planner, acc, A0_pool, Ng, rng, hum_pool=None, cap_rule=True, acc_emp=None):
    """Closed-loop game. acc: baseline-trained acceptance model {'cell'(2,2,2), 'bk', 'bt'} applied to a
    random endpoint as decider; acc_emp (optional, (3 types, 2 status)): replaces the model by the target
    regime's empirical P(tie changes | recommended, type, status) (oracle sensitivity).
    hum_pool: (n, T, N) observed human masks of the target regime, one sampled per game (dropout process)."""
    agent.reset(Ng); planner.reset(Ng, rng)
    A = A0_pool[rng.integers(0, len(A0_pool), Ng)].astype(np.int64).copy()
    HUMs = hum_pool[rng.integers(0, len(hum_pool), Ng)] if hum_pool is not None else np.ones((Ng, T, N), bool)
    coop = np.full((Ng, T), np.nan); dens = np.zeros((Ng, T)); cap = np.ones((Ng, N))
    payCs = np.full((Ng, T), np.nan); payDs = np.full((Ng, T), np.nan); fD = np.full((Ng, T), np.nan)
    nrec = np.zeros(Ng); nchg = np.zeros(Ng); welfare = np.zeros(Ng); kD = np.full((Ng, T), np.nan); kC = np.full((Ng, T), np.nan)
    a_prev = c_prev = nsame_prev = pay_prev = Aprev = None
    accrate_prev = np.full(Ng, 0.5)
    ii, jj = IU
    for t in range(T):
        hum = HUMs[:, t]
        X = node_features(t, A, a_prev, c_prev, nsame_prev, pay_prev, A_prev=Aprev)
        ch, a, feas = _step_actions(agent, t, X, A, cap, hum, rng, a_prev, cap_rule)
        k = A.sum(-1); nsame = np.einsum('gij,gj->gi', A, a).astype(float)
        piC = B * nsame - Cc * k; piD = B * nsame
        pay = np.where(a == 1, piC, piD); cap = cap + pay
        hf = hum.astype(float)
        with np.errstate(invalid='ignore', divide='ignore'):
            coop[:, t] = (ch * hf).sum(1) / hf.sum(1)
            payCs[:, t] = (pay * a * hf).sum(1) / (a * hf).sum(1); payDs[:, t] = (pay * (1 - a) * hf).sum(1) / ((1 - a) * hf).sum(1)
            kC[:, t] = (k * a * hf).sum(1) / (a * hf).sum(1); kD[:, t] = (k * (1 - a) * hf).sum(1) / ((1 - a) * hf).sum(1)
            if t > 0:
                fD[:, t] = (X['f'] * (1 - c_prev) * hf).sum(1) / ((1 - c_prev) * hf).sum(1)
        welfare += (pay * hf).sum(1) / np.maximum(hf.sum(1), 1)
        agent.learn(ch, piC, piD)
        dens[:, t] = A[:, ii, jj].mean(1)
        if t == T - 1:
            break
        rec = planner.recommend(t, A, a, rng)
        st = A[:, ii, jj]; typ = edge_type(a)
        dec_is_i = rng.random(rec.shape) < 0.5
        a_dec = np.where(dec_is_i, a[:, ii], a[:, jj]); a_ref = np.where(dec_is_i, a[:, jj], a[:, ii])
        kdec = np.where(dec_is_i, k[:, ii], k[:, jj])
        hdec = np.where(dec_is_i, hum[:, ii], hum[:, jj])
        val = 1 - st
        if acc_emp is None:
            pacc = sig(acc['cell'][val, a_dec, a_ref] + acc['bk'] * kdec + acc['bt'] * (t / (T - 1)))
        else:
            pacc = np.asarray(acc_emp)[typ, st]
        pacc = np.where(hdec, pacc, accrate_prev[:, None])
        accept = rng.random(rec.shape) < pacc
        change = rec & accept
        with np.errstate(invalid='ignore', divide='ignore'):
            hr = (rec & hdec).sum(1); accrate_prev = np.where(hr > 0, (change & hdec).sum(1) / np.maximum(hr, 1), accrate_prev)
        nrec += rec.sum(1); nchg += change.sum(1)
        newst = np.where(change, 1 - st, st)
        Aprev = A.copy()
        A[:, ii, jj] = newst; A[:, jj, ii] = newst
        a_prev, c_prev, nsame_prev, pay_prev = a, ch, nsame, pay
    kf = A.sum(-1)
    degbias = np.array([kf[g][a[g] == 1].mean() - kf[g][a[g] == 0].mean() if 0 < a[g].sum() < N else np.nan for g in range(Ng)])
    return {'coop': coop, 'density': dens, 'assort': assortativity(A, a), 'degbias': degbias,
            'capital': cap.mean(1), 'welfare': welfare, 'n_rec': nrec, 'n_change': nchg,
            'payC': payCs, 'payD': payDs, 'f_prevD': fD, 'kC': kC, 'kD': kD}
