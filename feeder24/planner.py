"""Task C: shedding plan per grid station and day.

replay_cost() implements the official replay rules 1-6 exactly (used for scoring backtests and in the UI).
plan_station() solves a small MILP (scipy / HiGHS) per station-day:
  variables  s[j,t]  shed (binary, non-critical feeders only; critical feeders are never shed)
             r1..r3[j,t]  pick-up indicators (feeder back on after >=1, >=2, >=3 shed hours) -> load x (1 + 0.12 k)
             e[j,t]  hours beyond 2 in a row   (rule 6, exact: e >= s_t + s_t-1 + s_t-2 - 2)
             d[j]    hours beyond 6 per day    (rule 5)
             ov[t]   accept an overload in hour t (only chosen when no plan can keep the station under supply)
  constraint planned station load (forecast x (1+margin) + buffer, incl. pick-up) <= available_mw unless ov[t]
  objective  sum demand*priority*s + 15*e + 15*d + overload cost
The margin and buffer are tuned on backtest days against real demand (pipeline.tune_margin).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

PICKUP = 0.12
K_CAP = 3
DAILY_LIMIT, RUN_LIMIT = 6, 2
PEN_CRIT, PEN_DAILY, PEN_RUN = 30.0, 15.0, 15.0


def replay_cost(shed: np.ndarray, demand: np.ndarray, avail: np.ndarray, weight: np.ndarray,
                critical: np.ndarray, detail: bool = False):
    """shed, demand: [n_feeders, 24]; avail: [24]; weight, critical: [n_feeders]. Returns total cost (or dict)."""
    n, T = demand.shape
    k = np.zeros(n, int)
    crit = critical.astype(bool)
    eff = shed.astype(bool) & ~crit[:, None]
    cost_unserved = cost_overload = 0.0
    overload_hours = []
    pen_crit = PEN_CRIT * float((shed.astype(bool) & crit[:, None]).sum())
    load_drawn = np.zeros((n, T))
    for t in range(T):
        on = ~eff[:, t]
        draw = np.where(on, demand[:, t] * (1 + PICKUP * np.minimum(k, K_CAP)), 0.0)
        load_drawn[:, t] = draw
        if draw.sum() > avail[t] + 1e-9:
            cost_overload += float((demand[:, t] * weight).sum())
            overload_hours.append(t)
            k = np.where(eff[:, t], k + 1, 0)      # only hours you shed count towards k
        else:
            cost_unserved += float((demand[:, t] * weight * eff[:, t]).sum())
            k = np.where(eff[:, t], k + 1, 0)
    daily = np.maximum(eff.sum(axis=1) - DAILY_LIMIT, 0).sum()
    run_extra = 0
    for j in range(n):
        run = 0
        for t in range(T):
            run = run + 1 if eff[j, t] else 0
            run_extra += run > RUN_LIMIT
    total = cost_unserved + cost_overload + pen_crit + PEN_DAILY * daily + PEN_RUN * run_extra
    if not detail:
        return total
    return dict(total=total, unserved=cost_unserved, overload=cost_overload, overload_hours=overload_hours,
                critical_pen=pen_crit, daily_pen=PEN_DAILY * daily, run_pen=PEN_RUN * run_extra, drawn=load_drawn)


def plan_station(demand_fc: np.ndarray, avail: np.ndarray, weight: np.ndarray, critical: np.ndarray,
                 margin: float = 0.05, buffer_mw: float = 0.0, time_limit: float = 120.0,
                 node_limit: int = 60) -> np.ndarray:
    """Returns shed [n, 24] (0/1). demand_fc is the point forecast in MW."""
    n, T = demand_fc.shape
    shed = np.zeros((n, T), int)
    plan_d = demand_fc * (1 + margin)
    crit = critical.astype(bool)
    nc = np.where(~crit)[0]
    crit_load = plan_d[crit].sum(axis=0) if crit.any() else np.zeros(T)
    buffer_mw = np.broadcast_to(np.asarray(buffer_mw, float), (T,))   # scalar or per-hour MW buffer
    need = plan_d.sum(axis=0) + buffer_mw > avail
    if not need.any() or len(nc) == 0:
        return shed
    m = len(nc)
    D = plan_d[nc]                                   # planning demand (with margin)
    C = demand_fc[nc] * weight[nc][:, None]          # expected unserved cost per shed hour
    # variable layout
    idx = {}
    pos = 0
    for name in ("s", "r1", "r2", "r3", "e"):
        idx[name] = pos
        pos += m * T
    idx["d"] = pos
    pos += m
    idx["ov"] = pos
    pos += T
    nv = pos
    v = lambda name, j, t: idx[name] + j * T + t

    c = np.zeros(nv)
    integrality = np.zeros(nv)
    lb, ub = np.zeros(nv), np.ones(nv)
    for j in range(m):
        for t in range(T):
            c[v("s", j, t)] = C[j, t]
            integrality[v("s", j, t)] = 1
            c[v("e", j, t)] = PEN_RUN
            ub[v("e", j, t)] = 1
    c[idx["d"]: idx["d"] + m] = PEN_DAILY
    ub[idx["d"]: idx["d"] + m] = T
    full_cost = (demand_fc * weight[:, None]).sum(axis=0)
    for t in range(T):
        c[idx["ov"] + t] = full_cost[t] * 1.5 + 50   # overload: whole station charged (+ risk premium)
        integrality[idx["ov"] + t] = 1
        if not need[t]:
            ub[idx["ov"] + t] = 0

    ri, ci, vals = [], [], []
    lo, hi = [], []
    r = 0

    def add(coefs, l, u):
        nonlocal r
        for col, val in coefs:
            ri.append(r)
            ci.append(col)
            vals.append(val)
        lo.append(l)
        hi.append(u)
        r += 1

    for j in range(m):
        for t in range(T):
            s = lambda tt: v("s", j, tt)
            if t >= 1:   # r1 >= s[t-1] - s[t]
                add([(v("r1", j, t), 1), (s(t - 1), -1), (s(t), 1)], 0, np.inf)
            else:
                ub[v("r1", j, t)] = 0
            if t >= 2:   # r2 >= s[t-1] + s[t-2] - s[t] - 1
                add([(v("r2", j, t), 1), (s(t - 1), -1), (s(t - 2), -1), (s(t), 1)], -1, np.inf)
                add([(v("e", j, t), 1), (s(t), -1), (s(t - 1), -1), (s(t - 2), -1)], -2, np.inf)
            else:
                ub[v("r2", j, t)] = 0
                ub[v("e", j, t)] = 0
            if t >= 3:
                add([(v("r3", j, t), 1), (s(t - 1), -1), (s(t - 2), -1), (s(t - 3), -1), (s(t), 1)], -2, np.inf)
            else:
                ub[v("r3", j, t)] = 0
        # an accepted breaker trip makes shedding in that hour pointless: s <= 1 - ov
        for t in range(T):
            add([(v("s", j, t), 1), (idx["ov"] + t, 1)], -np.inf, 1)
        # rule 5: d >= sum s - 6
        add([(idx["d"] + j, 1)] + [(v("s", j, t), -1) for t in range(T)], -DAILY_LIMIT, np.inf)
    bigM = plan_d.sum(axis=0).max() * 2 + 100
    for t in range(T):
        coefs = []
        for j in range(m):
            coefs.append((v("s", j, t), -D[j, t]))
            for name in ("r1", "r2", "r3"):
                coefs.append((v(name, j, t), PICKUP * D[j, t]))
        coefs.append((idx["ov"] + t, -bigM))
        rhs = avail[t] - buffer_mw[t] - crit_load[t] - D[:, t].sum()
        add(coefs, -np.inf, rhs)
    A = coo_matrix((vals, (ri, ci)), shape=(r, nv)).tocsr()
    res = milp(c, constraints=LinearConstraint(A, lo, hi), integrality=integrality, bounds=Bounds(lb, ub),
               options={"time_limit": time_limit, "node_limit": node_limit, "mip_rel_gap": 1e-3, "disp": False})
    # node_limit (not wall-clock) is what normally stops the search -> the same plan on every machine / run
    if res.x is None:
        return greedy_station(demand_fc, avail, weight, critical, margin, buffer_mw)
    x = np.round(res.x).astype(int)
    for jj, j in enumerate(nc):
        shed[j] = x[idx["s"] + jj * T: idx["s"] + (jj + 1) * T]
    # if an overload was accepted in an hour, shedding there buys nothing: switch those sheds off
    ov = x[idx["ov"]: idx["ov"] + T].astype(bool)
    shed[:, ov] = 0
    return shed


def greedy_station(demand_fc, avail, weight, critical, margin=0.05, buffer_mw=0.0):
    """Fallback: hour by hour, shed the cheapest non-critical feeders (cost per MW) until under supply."""
    n, T = demand_fc.shape
    shed = np.zeros((n, T), int)
    k = np.zeros(n, int)
    crit = critical.astype(bool)
    pd_ = demand_fc * (1 + margin)
    buffer_mw = np.broadcast_to(np.asarray(buffer_mw, float), (T,))
    run = np.zeros(n, int)
    for t in range(T):
        load = pd_[:, t] * (1 + PICKUP * np.minimum(k, K_CAP))
        excess = load.sum() + buffer_mw[t] - avail[t]
        order = sorted(np.where(~crit)[0], key=lambda j: (run[j] >= RUN_LIMIT) * 1e3 + (shed[j, :t].sum() >= DAILY_LIMIT) * 1e3
                       + weight[j] * demand_fc[j, t] / max(load[j], 1e-6))
        chosen = []
        for j in order:
            if excess <= 0:
                break
            chosen.append(j)
            excess -= load[j]
        if excess > 0:
            chosen = []          # cannot avoid overload; shedding would only add cost
        for j in range(n):
            if j in chosen:
                shed[j, t] = 1
                k[j] += 1
                run[j] += 1
            else:
                k[j] = 0
                run[j] = 0
    return shed
