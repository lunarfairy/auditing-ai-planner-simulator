"""Build tables/tokens.json: every number quoted in the manuscript, formatted, from tables/*.csv and paper_numbers.json.
Usage: python code/make_tokens.py [tables_dir]"""
import os, json, sys
import numpy as np, pandas as pd

TAB = sys.argv[1] if len(sys.argv) > 1 else 'tables'
os.makedirs(TAB, exist_ok=True)
N = json.load(open(f'{TAB}/paper_numbers.json'))
rd = lambda f: pd.read_csv(f'{TAB}/{f}', keep_default_na=False, na_values=[''])
T2 = rd('table2_fit_and_transfer.csv').set_index('model'); CL = rd('table_closed_loop.csv'); P3 = rd('table3_parameters.csv')
INV = rd('table_invariance.csv').set_index('model'); PR = rd('table_loro_by_regime.csv'); QD = rd('table_quadrature.csv').set_index('model')
AT = rd('table_acceptance_transport.csv'); ED1 = rd('ed_table1_descriptives.csv').set_index('regime')
K = {}
f2 = lambda x: f'{x:.2f}'; f3 = lambda x: f'{x:.3f}'; f1 = lambda x: f'{x:.1f}'
def sg(x, d=2):
    s = f'{x:+.{d}f}'; return s.replace('-', '−')
def mn(x, d=3):
    return f'{x:.{d}f}'.replace('-', '−')
def pct(x): return f'{100 * x:.0f}%'.replace('-', '−')
def ci(lo, hi, d=2): return f'[{mn(lo, d)}, {mn(hi, d)}]'

# sample and reconstruction
K['n_part'] = f"{N['n_participants']:,}"; K['n_groups'] = str(N['recon_n_groups']); K['n_dec_all'] = f"{N['recon_n_human_decisions']:,}"
K['n_dec_mod'] = f"{N['n_decisions_modelled']:,}"; K['n_infeas'] = str(N['recon_n_infeasible_human'])
K['infeas_maxconn'] = str(N['recon_infeasible_by_condition']['Max. connectivity']); K['infeas_neutral'] = str(N['recon_infeasible_by_condition']['Neutral planner'])
K['payoff_match'] = f"{100 * N['recon_payoff_match']:.2f}%"; K['n_pay_mis'] = str(N['recon_n_payoff_mismatch'])
K['action_match'] = f"{100 * N['recon_action_match_choice_vs_edgelog']:.2f}%"; K['n_act_mis'] = str(N['recon_n_action_mismatch'])
K['n_boundary'] = str(N['recon_n_boundary_human']); K['acc_records'] = f"{N['recon_acceptance_records']:,}"
K['bot_node_rounds'] = f"{N['recon_bot_node_rounds']:,}"; K['n_replaced'] = str(N['recon_participants_ever_replaced'])
K['dec_human_decider'] = f"{N['recon_dec_records_human_decider']:,}"
# GLMM replication
g = N['glmm']; c = N['glmm_contrasts']
K['glmm_n'] = f"{N['glmm_n']:,}"
for nm, key in [('released_columns', 'rel'), ('reconstructed_contemporaneous', 'con'), ('reconstructed_lagged', 'lag')]:
    K[f'glmm_{key}_f'] = mn(g[nm]['coef'][3]); K[f'glmm_{key}_nll'] = f"{g[nm]['nll']:,.1f}"; K[f'glmm_{key}_fraw'] = mn(g[nm]['coef_raw'][3], 2)
K['glmm_d_rel_lag'] = f1(c['released_minus_lagged']['delta_loglik']); K['glmm_d_rel_lag_se'] = f1(c['released_minus_lagged']['cluster_boot_se'])
K['glmm_d_con_lag'] = f1(c['contemp_minus_lagged']['delta_loglik']); K['glmm_d_con_lag_se'] = f1(c['contemp_minus_lagged']['cluster_boot_se'])
K['glmm_d_rel_con'] = f1(-c['released_minus_contemp']['delta_loglik']); K['glmm_d_rel_con_se'] = f1(c['released_minus_contemp']['cluster_boot_se'])
ca = N['glmm_column_agreement']
K['agree_static_lag'] = pct(ca['Static network']['nC_lag']); K['agree_random_lag'] = pct(ca['Random rec.']['nC_lag'])
K['agree_cc_k'] = f"{100 * ca['Coop. clustering']['k']:.1f}%"
# quadrature
K['quad_full_gh30'] = f"{QD.loc['full', 'GH30']:,.1f}"; K['quad_full_gh240'] = f"{QD.loc['full', 'GH240']:,.1f}"
K['quad_full_agh40'] = f"{QD.loc['full', 'AGH40']:,.2f}"; K['quad_maxdiff_agh40_gh240'] = f"{(QD['AGH40'] - QD['GH240']).abs().max():.2f}"
K['quad_gh30_worse_min'] = f1((QD['gh30_estimate_nll_accurate'] - QD['nll_agh80_refit']).min()); K['quad_gh30_worse_max'] = f1((QD['gh30_estimate_nll_accurate'] - QD['nll_agh80_refit']).max())
K['quad_gh30_grad_min'] = f"{QD['gh30_estimate_grad_accurate'].min():.0f}"; K['quad_gh30_grad_max'] = f"{QD['gh30_estimate_grad_accurate'].max():.0f}"
K['quad_param_agh'] = f"{QD['max_abs_param_diff_agh40_vs_agh80'].max():.3f}"
K['quad_param_gh30_max'] = f"{QD['max_abs_param_diff_gh30_vs_agh40'].max():.2f}"
K['quad_nmodels'] = str(len(QD))
# descriptives
for r, s in [('Static network', 'static'), ('Random rec.', 'random'), ('Coop. clustering', 'clustering'), ('GraphNet planner', 'graphnet'),
             ('Encourag. planner', 'enc'), ('Neutral planner', 'neutral'), ('Max. connectivity', 'maxconn')]:
    d = ED1.loc[r]
    K[f'fin_{s}'] = f3(d.coop_r15_group); K[f'finp_{s}'] = f3(d.coop_r15_pooled); K[f'payC_{s}'] = f3(d.pay_coop); K[f'payD_{s}'] = f3(d.pay_def)
    K[f'pcd_{s}'] = f3(d.P_C_after_D); K[f'shD_{s}'] = f3(d.share_seen_prev_D); K[f'kD_{s}'] = f2(d.degree_prev_D); K[f'kC_{s}'] = f2(d.degree_prev_C)
    K[f'rep_{s}'] = str(int(d.participants_replaced))
K['r1_lo'] = f2(ED1.coop_r1_group.min()); K['r1_hi'] = f2(ED1.coop_r1_group.max())
K['grp_se_static'] = f3(N['human_final_group_se']['static']); K['grp_se_maxconn'] = f3(N['human_final_group_se']['maxconn'])
# decision-level transfer
def tg(m, col): return T2.loc[m, col]
for m in ['full', 'lc3', 'lc2', 'mcc_fs', 'mcc_net', 'mcc_ewa', 'mcc_imit', 'ewa', 'selfish', 'imit', 'null', 'cc', 'mcc', 'fs', 'pub_lag', 'pub_contemp',
          'bot_contemp', 'full-scale', 'full-netfb', 'full-rl', 'full-int', 'full-persist', 'mcc_rl', 'mcc_nl']:
    k_ = m.replace('-', '_')
    K[f'loro_{k_}'] = sg(tg(m, 'loro_gain')); K[f'loro_{k_}_se'] = f2(tg(m, 'loro_se'))
    K[f'b2n_{k_}'] = sg(tg(m, 'b2n_gain')); K[f'b2n_{k_}_se'] = f2(tg(m, 'b2n_se'))
for m in T2.index:
    k_ = m.replace('-', '_')
    K[f'aic_{k_}'] = f"{tg(m, 'AIC'):,.1f}"; K[f'nll_{k_}'] = f"{tg(m, 'nll'):,.1f}"; K[f'k_{k_}'] = str(int(tg(m, 'k')))
    K[f'brier_{k_}'] = f"{tg(m, 'brier_r2_15'):.4f}"; K[f'auc_{k_}'] = f"{tg(m, 'auc_r2_15'):.3f}"
K['auc_lo'] = f2(T2.auc_r2_15.min()); K['auc_hi'] = f2(T2.auc_r2_15.max())
K['brier_full_all'] = f"{tg('full', 'brier_all'):.4f}"
pc = N['paired']
for key in pc:
    k_ = key.replace('-', '_')
    K[f'pair_{k_}'] = sg(pc[key]['loro']); K[f'pair_{k_}_se'] = f2(pc[key]['loro_se']); K[f'pairb_{k_}'] = sg(pc[key]['b2n']); K[f'pairb_{k_}_se'] = f2(pc[key]['b2n_se'])
for r in PR.itertuples():
    s = {'Static network': 'static', 'Random rec.': 'random', 'Coop. clustering': 'clustering', 'GraphNet planner': 'graphnet', 'Encourag. planner': 'enc',
         'Neutral planner': 'neutral', 'Max. connectivity': 'maxconn'}[r.held_out_regime]
    K[f'reg_{r.model}_{s}'] = sg(r.gain_x100); K[f'reg_{r.model}_{s}_se'] = f2(r.se_x100); K[f'reg_{r.model}_{s}_p'] = f'{r.p_holm:.3f}' if r.p_holm >= 0.001 else '<0.001'
K['n_sig_full'] = str(int((PR[PR.model == 'full'].p_holm < 0.05).sum()))
# closed loop
def cl(m, tag, var='main'):
    return CL[(CL.model == m) & (CL.tag == tag) & (CL.variant == var)].iloc[0]
for m, tag, key in [('published', 'published', 'pub'), ('pub_contemp', 'baseline_trained', 'pcon_b'), ('pub_lag', 'baseline_trained', 'plag_b'),
                    ('bot', 'baseline_trained', 'bot_b'), ('full', 'baseline_trained', 'full_b'), ('lc3', 'baseline_trained', 'lc3_b'), ('lc2', 'baseline_trained', 'lc2_b'),
                    ('pub_contemp', 'loco', 'pcon_l'), ('pub_lag', 'loco', 'plag_l'), ('bot', 'loco', 'bot_l'), ('full', 'loco', 'full_l'), ('lc3', 'loco', 'lc3_l'),
                    ('lc2', 'loco', 'lc2_l'), ('mcc_fs', 'loco', 'mccfs_l'), ('ewa', 'loco', 'ewa_l'), ('selfish', 'loco', 'selfish_l'), ('cc', 'loco', 'cc_l'),
                    ('mcc', 'loco', 'mcc_l'), ('mcc_ewa', 'loco', 'mccewa_l'), ('imit', 'loco', 'imit_l'), ('full-scale', 'loco', 'fullnoscale_l'),
                    ('fs', 'loco', 'fs_l'), ('mcc_net', 'all_data', 'mccnet_a'), ('full', 'all_data', 'full_a'), ('bot', 'all_data', 'bot_a'), ('lc2', 'all_data', 'lc2_a')]:
    r = cl(m, tag)
    K[f'mae_{key}'] = f3(r.MAE); K[f'mae_{key}_ci'] = ci(r.MAE_lo, r.MAE_hi, 3); K[f'rho_{key}'] = f2(r.rank_corr)
    for s in ['static', 'random', 'clustering', 'graphnet', 'encouragement', 'neutral', 'maxconn']:
        K[f'err_{key}_{s}'] = sg(r[f'err_{s}'], 3)
    K[f'traj_{key}'] = f3(r.traj_RMSE); K[f'dens_{key}'] = f3(r.density_MAE)
cp = N['closed_loop_paired']
for key, v in cp.items():
    k_ = key.replace('[', '_').replace(']', '').replace('-', '_minus_')
    K[f'cpd_{k_}'] = sg(v['diff'], 3); K[f'cpd_{k_}_ci'] = ci(v['lo'], v['hi'], 3)
pu = N['closed_loop_param_uncertainty']
K['pu_full'] = ci(pu['full']['lo'], pu['full']['hi'], 3); K['pu_bot'] = ci(pu['bot']['lo'], pu['bot']['hi'], 3)
K['mcse'] = f3(N['mcse_final_typical'])
for v in ['no_dropout', 'no_capital', 'acc_empirical', 'log_surrogates']:
    K[f'mae_full_l_{v}'] = f3(cl('full', 'loco', v).MAE); K[f'mae_pub_{v}'] = f3(cl('published', 'published', v).MAE)
    K[f'err_full_l_{v}_maxconn'] = sg(cl('full', 'loco', v).err_maxconn, 3)
K['range_full_l_var'] = f'{min(cl("full", "loco", v).MAE for v in ["main", "no_dropout", "no_capital", "acc_empirical", "log_surrogates"]):.3f}–{max(cl("full", "loco", v).MAE for v in ["main", "no_dropout", "no_capital", "acc_empirical", "log_surrogates"]):.3f}'
K['range_pub_var'] = f'{min(cl("published", "published", v).MAE for v in ["main", "no_dropout", "no_capital", "acc_empirical", "log_surrogates"]):.3f}–{max(cl("published", "published", v).MAE for v in ["main", "no_dropout", "no_capital", "acc_empirical", "log_surrogates"]):.3f}'
# share of reduction
pub = cl('published', 'published').MAE; pcon = cl('pub_contemp', 'baseline_trained').MAE; plag = cl('pub_lag', 'baseline_trained').MAE
K['share_timing'] = pct((pcon - plag) / (pub - plag)); K['share_reest'] = pct((pub - pcon) / (pub - plag))
K['d_reest'] = f3(pub - pcon); K['d_timing'] = f3(pcon - plag)
K['d_timing_l'] = f3(cl('pub_contemp', 'loco').MAE - cl('pub_lag', 'loco').MAE)
# network calibration
nc = json.load(open(f'{TAB}/network_calibration.json'))
K['dens_hum_graphnet'] = f3(nc['full|loco']['graphnet']['density_hum'][-1]); K['dens_sim_graphnet'] = f3(nc['full|loco']['graphnet']['density_sim'][-1])
K['fD_sim_graphnet'] = f3(nc['full|loco']['graphnet']['f_prevD_sim'][-1])
# acceptance model
acc = N['acceptance']; K['acc_n'] = f"{acc['n']:,}"; K['acc_bk'] = mn(acc['coef'][8]); K['acc_bk_se'] = f3(acc['se_cluster'][8])
am = N['acceptance_transport_mae_by_regime']
K['acc_mae_lo'] = f3(min(v['mae_weighted'] for v in am.values())); K['acc_mae_hi'] = f3(max(v['mae_weighted'] for v in am.values()))
mx = N['acceptance_transport_max_abs']; K['acc_maxerr'] = sg(mx['error'], 3); K['acc_maxerr_cell'] = f"{mx['regime'].replace('Encourag.', 'encouragement').replace(' planner', '')} {mx['type']} {mx['valence']}"
# parameters
def par(m, p):
    r = P3[(P3.model == m) & (P3.param == p)].iloc[0]; return r
for m in ['full', 'mcc_fs']:
    for p in P3[P3.model == m].param:
        r = par(m, p); K[f'p_{m}_{p}'] = mn(r.est); K[f'p_{m}_{p}_ci'] = ci(r.boot_lo, r.boot_hi)
K['sigma_full'] = f2(np.exp(par('full', 'ls').est)); K['sigma_full_ci'] = ci(np.exp(par('full', 'ls').boot_lo), np.exp(par('full', 'ls').boot_hi))
fd = N['full_derived']
for k, v in fd.items():
    kk = k.replace('.', '')
    K[f'd_{kk}'] = mn(v['est'], 2); K[f'd_{kk}_ci'] = ci(v['lo'], v['hi'])
K['r_mccfs'] = mn(N['mcc_fs_ratio']['est'], 2); K['r_mccfs_ci'] = ci(N['mcc_fs_ratio']['lo'], N['mcc_fs_ratio']['hi'])
K['r_full'] = mn(N['full_ratio']['est'], 2); K['r_full_ci'] = ci(N['full_ratio']['lo'], N['full_ratio']['hi'])
for m in ['ewa', 'mcc_ewa']:
    for kk, v in N[f'{m}_natural'].items(): K[f'{m}_{kk}'] = f2(v)
pm = {p: par('mcc_imit', p).est for p in ['bI', 'bIh']}; K['p_mcc_imit_bI'] = mn(pm['bI']); K['p_mcc_imit_bI_se'] = f3(par('mcc_imit', 'bI').se_hessian)
# neutralisation
hg = N['human_gaps']; K['hg_gn'] = f3(hg['graphnet_static']); K['hg_enc'] = f3(hg['encouragement_static']); K['hg_mx'] = f3(hg['static_maxconn'])
ko = N['ko']
def kg(t, g, k): return ko[f'{t}|{g}|{k}']
for t, tk in [('ko_prob', 'p'), ('ko_index', 'i'), ('ko_lc3', 'l')]:
    for g, gk in [('graphnet_static', 'gn'), ('encouragement_static', 'enc'), ('static_maxconn', 'mx')]:
        K[f'gap_{tk}_{gk}'] = f3(kg(t, g, 'none')['sim_gap'])
        for ch in ['cc', 'scale', 'netfb', 'rl', 'persist', 'cc+scale']:
            key = f'{t}|{g}|{ch}'
            if key in ko:
                K[f'gap_{tk}_{gk}_{ch.replace("+", "")}'] = mn(ko[key]['sim_gap']); K[f'sh_{tk}_{gk}_{ch.replace("+", "")}'] = pct(ko[key]['share_removed'])
K['simhum_gn'] = pct(kg('ko_prob', 'graphnet_static', 'none')['sim_gap'] / hg['graphnet_static'])
K['simhum_enc'] = pct(kg('ko_prob', 'encouragement_static', 'none')['sim_gap'] / hg['encouragement_static'])
K['simhum_mx'] = pct(kg('ko_prob', 'static_maxconn', 'none')['sim_gap'] / hg['static_maxconn'])
kb = N['ko_boot']
for g, gk in [('graphnet_static', 'gn'), ('encouragement_static', 'enc'), ('static_maxconn', 'mx')]:
    for ch in ['cc', 'scale']:
        K[f'shci_{gk}_{ch}'] = f"[{100 * kb[f'{g}|{ch}']['lo']:.0f}%, {100 * kb[f'{g}|{ch}']['hi']:.0f}%]".replace('-', '−')
    K[f'basegap_ci_{gk}'] = ci(kb[f'{g}|cc']['base_gap_lo'], kb[f'{g}|cc']['base_gap_hi'], 3)
sh = N['shapley']
for g, gk in [('graphnet_static', 'gn'), ('encouragement_static', 'enc'), ('static_maxconn', 'mx')]:
    for ch, v in sh[g]['shapley_share'].items(): K[f'shap_{gk}_{ch}'] = pct(v)
# invariance
for m in INV.index:
    r = INV.loc[m]; k_ = m.replace('-', '_')
    K[f'inv_{k_}_lr'] = f1(r.LR); K[f'inv_{k_}_df'] = str(int(r.df_effective)); K[f'inv_{k_}_dfn'] = str(int(r.df_nominal))
    K[f'inv_{k_}_lrdf'] = f2(r.LR_per_df_effective)
    if pd.notna(r.get('pred_discrepancy_mean')): K[f'inv_{k_}_pd'] = f3(r.pred_discrepancy_mean)
    if pd.notna(r.get('LR_levels')):
        K[f'inv_{k_}_lev'] = f1(r.LR_levels); K[f'inv_{k_}_het'] = f1(r.LR_heterogeneity_isolation); K[f'inv_{k_}_mot'] = f1(r.LR_motive_slopes)
        K[f'inv_{k_}_flev'] = pct(r.LR_levels / r.LR)
    if pd.notna(r.get('null_LR_mean')):
        K[f'inv_{k_}_null'] = f1(r.null_LR_mean); K[f'inv_{k_}_q95'] = f1(r.null_LR_q95); K[f'inv_{k_}_p'] = f'{r.p_boot:.2f}'; K[f'inv_{k_}_nnull'] = str(int(r.n_null))
        K[f'inv_{k_}_nullmot'] = f1(r.null_motive_mean)
K['inv_min_lrdf'] = f2(INV.LR_per_df_effective.min()); K['inv_max_lrdf'] = f2(INV.LR_per_df_effective.max())
# recovery
ra, rb = N['recovery_AIC'], N['recovery_BIC']
for m in ra: K[f'recA_{m}'] = str(ra[m]); K[f'recB_{m}'] = str(rb[m])
# latent classes
lc = N['lc3']['classes']
for j, cc_ in enumerate(lc, start=1):
    K[f'lc{j}_w'] = f"{100 * cc_['weight']:.1f}%"; K[f'lc{j}_wci'] = f"[{100 * cc_['weight_lo']:.1f}%, {100 * cc_['weight_hi']:.1f}%]"
    K[f'lc{j}_open'] = f2(cc_['open_coop'])
    for p in ['gC', 'gD', 'bf', 'ba']:
        K[f'lc{j}_{p}'] = mn(cc_[p], 2); K[f'lc{j}_{p}_ci'] = ci(cc_[f'{p}_lo'], cc_[f'{p}_hi'])
K['lc_entropy'] = f2(N['lc3']['entropy_rel']); K['lc_maxpost'] = f2(N['lc3']['mean_max_post'])
# support
K['sup_gn_lowf'] = str(N['support_graphnet_prevD_f_le_025']); K['sup_mx_lowf'] = str(N['support_maxconn_prevD_f_le_025'])
json.dump(K, open(f'{TAB}/tokens.json', 'w'), indent=0, ensure_ascii=False)
print(len(K), 'tokens')
