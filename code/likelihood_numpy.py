"""Independent NumPy reference implementation of the marginal likelihood (no PyTorch).

Usage: python likelihood_numpy.py [results/fits_full.json]
Re-evaluates the published estimates of 10 core continuous-heterogeneity models with a
non-adaptive 200-node Gauss-Hermite rule and compares with the reported negative log-likelihoods.
"""
import os, sys, json
import numpy as np

B, Cc = 0.10, 0.05


def default_panel_path():
    for p in ('panel.npz', os.path.join('data', 'panel.npz'),
              os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'panel.npz')):
        if os.path.exists(p):
            return p
    return 'panel.npz'


def features(path=None):
    D = np.load(default_panel_path() if path is None else path); A = D['A'].astype(int); ACT = D['ACT'].astype(int); CH = D['CHOICE'].astype(int)
    HUM, FEAS = D['HUM'], D['FEAS']; PAYOWN = np.where(np.isfinite(D['PAYREC']), D['PAYREC'], D['PAY'])
    G, T, N, _ = A.shape
    deg = A.sum(-1); nsame = np.einsum('gtij,gtj->gti', A, ACT)
    nobs = np.zeros_like(nsame); nobs[:, 1:] = np.einsum('gtij,gtj->gti', A[:, 1:], ACT[:, :-1])
    gi = [(g, i) for g in range(G) for i in range(N) if HUM[g, :, i].any()]
    g = np.array([x[0] for x in gi]); i = np.array([x[1] for x in gi])
    X = {'y': np.clip(CH[g, :, i], 0, 1).astype(float), 'm': (HUM[g, :, i] & FEAS[g, :, i]).astype(float),
         'k': deg[g, :, i].astype(float), 'nC': nobs[g, :, i].astype(float)}
    X['nD'] = X['k'] - X['nC']; X['f'] = np.where(X['k'] > 0, X['nC'] / np.maximum(X['k'], 1), 0.0); X['iso'] = (X['k'] == 0) * 1.0
    al = np.zeros_like(X['y']); al[:, 1:] = X['y'][:, :-1]; X['alag'] = al
    ne = np.zeros_like(X['k']); ne[:, 1:] = nsame[g, :-1, i]; X['dnC'] = np.where(np.arange(T)[None] > 0, X['nC'] - ne, 0.0)
    pl = np.zeros_like(X['k']); pl[:, 1:] = PAYOWN[g, :-1, i]; X['paylag'] = np.nan_to_num(pl)
    X['tau'] = np.tile(np.arange(T) / (T - 1), (len(gi), 1))
    return X


def motive(name, p, X):
    mcc = lambda: p['ba'] * X['alag'] + p['bf'] * X['f'] + p['baf'] * X['alag'] * X['f']
    if name == 'null': return 0.0
    if name == 'selfish': return p['bk'] * X['k']
    if name == 'cc': return p['bf'] * X['f']
    if name == 'fs': return p['gC'] * X['nC'] + p['gD'] * X['nD']
    if name == 'bot': return p['b1'] * X['k'] + p['b2'] * X['nC'] + p['b3'] * X['f']
    if name == 'mcc': return mcc()
    if name == 'mcc_fs': return mcc() + p['gC'] * X['nC'] + p['gD'] * X['nD']
    if name == 'mcc_net': return mcc() + p['r0'] * (1 - X['alag']) * X['dnC'] + p['r1'] * X['alag'] * X['dnC']
    if name == 'mcc_rl': return mcc() + p['bpi'] * X['paylag'] * (2 * X['alag'] - 1)
    if name == 'full':
        return (mcc() + p['gC'] * X['nC'] + p['gD'] * X['nD'] + p['r0'] * (1 - X['alag']) * X['dnC']
                + p['r1'] * X['alag'] * X['dnC'] + p['bpi'] * X['paylag'] * (2 * X['alag'] - 1))
    raise KeyError(name)


def nll(name, p, X, Q=200):
    z, w = np.polynomial.hermite.hermgauss(Q); z = z * np.sqrt(2); lw = np.log(w / np.sqrt(np.pi))
    eta = (p['b0'] + p['bt'] * X['tau'] + p['biso'] * X['iso'] + motive(name, p, X))[..., None] + np.exp(p['ls']) * z
    eta[:, 0, :] = p['g0'] + p['g1'] * z
    ll = X['y'][..., None] * -np.logaddexp(0, -eta) + (1 - X['y'][..., None]) * -np.logaddexp(0, eta)
    S = (X['m'][..., None] * ll).sum(1) + lw
    mx = S.max(1, keepdims=True)
    return float(-(mx[:, 0] + np.log(np.exp(S - mx).sum(1))).sum())


if __name__ == '__main__':
    fits = json.load(open(sys.argv[1] if len(sys.argv) > 1 else 'results/fits_full.json'))['results']
    X = features(sys.argv[2] if len(sys.argv) > 2 else None)
    for r in fits:
        if r.get('model') in ('null', 'selfish', 'cc', 'fs', 'bot', 'mcc', 'mcc_fs', 'mcc_net', 'mcc_rl', 'full'):
            p = dict(zip(r['names'], r['vec']))
            print(f"{r['name']:10s} reported {r['nll']:.3f}  numpy GH200 {nll(r['model'], p, X):.3f}")
