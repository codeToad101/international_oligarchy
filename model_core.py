"""
model_core.py -- agent definitions, shared structure

TWO CORE AGENTS:

  Country                    owns: endowment, institutions (resilience,
                            collapse threshold), backlash pressure, recovery
                            status, aggregate capture, RESOURCE HEALTH [A2].
                            does: produces output, depletes/regenerates its
                            resource stock [A4], accumulates backlash
                            (capture load + scarcity [A5]), collapses
                            (probabilistically).

  Oligarch                  owns: type, home country, industry preferences,
                            divestment propensity, liquid capital, offshore capital,
                            positions and capture stock in every country.
                            does: earns, settles insolvency, flees/divests
                            under perceived risk, chooses deployment, absorbs
                            seizure when a country collapses.

RELATIONSHIPS (goodwill on EVERY relationship; symmetric for now):
  oligarch <-> oligarch   Relations.G[a,b]  (O x O, G[a,b] == G[b,a])
  state    <-> oligarch   Relations.S[o,c]  (O x C, incl. home country)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

INDUSTRIES = ["agriculture", "energy", "mining", "manufacturing", "finance", "technology"]
NI = len(INDUSTRIES)


class OligarchType:
    CIVIL = "civil"
    RULING = "ruling"



@dataclass(frozen=True)
class Params:
    n_countries: int = 5
    oligs_per_country: int = 5
    n_ticks: int = 100
    n_specialty: int = 2
    specialty_range: Tuple[float, float] = (0.6, 1.0)
    nonspecialty_range: Tuple[float, float] = (0.0, 0.4)
    ruling_frac: float = 0.5
    capital_scale: float = 10.0
    init_home_frac: float = 0.5
    a_ref: float = 2.0

    #output pool and extraction vars
    price_bar: Tuple[float, ...] = (1.0, 1.6, 2.0, 1.4, 2.2, 2.5)
    yield_scale: float = 1.689
    q: float = 0.108
    op_cost: float = 0.04
    tullock_r: float = 1.0

    s_regen: float = 0.111               #logistic regeneration rate of resource_health
    s_dep: float = 0.065                 #depletion per unit extraction fraction h
    h_star: float = 0.607                 #abuse threshold on extraction fraction

    abuse_coef: float = 0.385             #extra per-tick damage rate
    s_floor: float = 0.05               #regen floor
    w_scar: float = 0.514                 #weight of scarcity in backlash load

    kmax: float = 0.85
    kappa: float = 0.5
    capture_adj: float = 0.3
    capture_rent: float = 0.5
    ruling_home_mult: float = 1.5
    civil_cost_mult: float = 1.0

    gamma: float = 0.08                 #Backlash Sensitivity - PRIMARY SWEEP PARAMETER
    b_decay: float = 0.159
    foreign_backlash_mult: float = 1.0
    shock_sd: float = 0.03

    h_max: float = 0.35
    h_width: float = 0.08
    seize_frac: float = 0.8
    foreign_exposed: bool = True
    resident_liquid_hit: float = 0.3
    recovery_ticks: int = 5
    recovery_output: float = 0.5

    #UNUSED SEGMENT
    price_dynamics: bool = False
    price_ar: float = 0.8
    price_sd: float = 0.10

    home_bonus: float = 0.6
    s_scale: float = 2.0
    foreign_stigma: float = 0.1
    init_overlap_coef: float = 3.0
    same_country_bonus: float = 0.3
    overlap_sign: float = -1.0          #PRIMARY SWEEP PARAMETER

    gw_decay: float = 0.07              #shared reversion rate
    lam_oo: float = 0.05                #shared build rate
    lam_inv: float = 0.04               #S rises with visible investment
    lam_cap: float = 0.15               #S falls with captured share of output
    sigma_gw: float = 0.02              #shared shock sd

    zeta_cap: float = 0.5
    zeta_bl: float = 0.5
    zeta_seize: float = 0.5
    eta: float = 0.15
    goodwill_pull: float = 0.05

    deploy_frac: float = 0.5
    logit_lambda: float = 5.0
    perc_sd: float = 0.10
    pref_alpha: float = 2.0
    flight_gain: float = 0.329
    flight_max: float = 0.5
    divest_gain: float = 0.5
    divest_max: float = 0.3
    fire_sale_loss: float = 0.3
    offshore_return: float = 0.02

    exit_floor_frac: float = 0.40
    exit_window: int = 10


class Noise:
    def __init__(self, seed: int, p: Params, n_olig: int):
        s = np.random.SeedSequence(seed).spawn(7)
        self.init = np.random.default_rng(s[0])
        self._price, self._back, self._perc, self._coll, self._goo, self._gos = (
            np.random.default_rng(x) for x in s[1:])
        self.p, self.n = p, n_olig

    def draw(self):
        p, O = self.p, self.n
        e_oo = np.triu(self._goo.standard_normal((O, O)), 1)
        e_oo = e_oo + e_oo.T
        return (
            self._price.standard_normal(NI),
            self._back.standard_normal(p.n_countries),
            self._perc.standard_normal((O, p.n_countries)),
            self._coll.random(p.n_countries),
            e_oo,
            self._gos.standard_normal((O, p.n_countries)),
        )


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    an = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    bn = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    return an @ bn.T


def gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n == 0 or x.sum() <= 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


class Relations:

    def __init__(self, G0: np.ndarray, S0: np.ndarray):
        self.G0, self.S0 = G0, S0
        self.G, self.S = G0.copy(), S0.copy()

    @staticmethod
    def initialize(p: Params, pref_share: np.ndarray, payoff_profile: np.ndarray,
                   home: np.ndarray, home_mask: np.ndarray) -> "Relations":
        O = pref_share.shape[0]
        align = cosine_similarity(pref_share, payoff_profile)              #(O,C)
        S0 = np.clip(p.home_bonus * home_mask + p.s_scale * (align - align.mean())
                     - p.foreign_stigma * (~home_mask), -1.0, 1.0)
        ov = cosine_similarity(pref_share, pref_share)
        off = ~np.eye(O, dtype=bool)
        same = (home[:, None] == home[None, :]).astype(float)
        G0 = p.overlap_sign * p.init_overlap_coef * (ov - ov[off].mean()) + p.same_country_bonus * same
        G0 = np.clip((G0 + G0.T) / 2.0, -1.0, 1.0)
        np.fill_diagonal(G0, 0.0)
        return Relations(G0, S0)


@dataclass
class Country:
    """
    Fixed traits
      idx, name
      baseline_wealth          scales resident oligarchs' starting capital
      institutional_resilience in [0.2,1]: makes capture harder and lets the
                               state absorb pressure (faster backlash decay)
      collapse_threshold       backlash level at which collapse hazard is 50% of h_max
      industry_endowment (NI,) specialist/generalist endowments
      payoff_profile (NI,)     endowment x price: the "potential payoffs" that
                               initialize goodwill
    State
      backlash_pressure        accumulated popular pressure (capture load + scarcity)
      recovery_left            ticks of reduced output after a collapse
      collapse_count
      industry_output (NI,)    this tick's output pool
      industry_capture (NI,)   total captured fraction of each industry (all oligarchs)
      domestic_capture         output-weighted captured fraction of the economy
      resource_health (NI,)    [A2] resource stock health s in [0,1] per industry;
                               scales output; NOT healed by collapse
      scarcity_pressure        [A4/A5] value-weighted mean of (1 - health); feeds backlash
      health_prev, abuse_rate  [A4] last tick's pre-update health and abuse intensity
                               (read by havoc attribution in B3)
    """
    idx: int
    name: str
    baseline_wealth: float
    institutional_resilience: float
    collapse_threshold: float
    industry_endowment: np.ndarray
    payoff_profile: np.ndarray
    backlash_pressure: float = 0.0
    recovery_left: int = 0
    collapse_count: int = 0
    industry_output: np.ndarray = field(default_factory=lambda: np.zeros(NI))
    industry_capture: np.ndarray = field(default_factory=lambda: np.zeros(NI))
    domestic_capture: float = 0.0
    resource_health: np.ndarray = field(default_factory=lambda: np.ones(NI))
    health_prev: np.ndarray = field(default_factory=lambda: np.ones(NI))
    abuse_rate: np.ndarray = field(default_factory=lambda: np.zeros(NI))
    scarcity_pressure: float = 0.0 
    unclaimed_assets: np.ndarray = field(default_factory=lambda: np.zeros(NI))
    wealth_returned_to_population: float = 0.0
    resident_oligarch_ids: List[str] = field(default_factory=list)
    relations: Optional[Relations] = field(default=None, repr=False)

    @property
    def in_recovery(self) -> bool:
        return self.recovery_left > 0

    def goodwill_with_oligarchs(self) -> np.ndarray:
        return self.relations.S[:, self.idx]

    def produce(self, price: np.ndarray, p: Params) -> np.ndarray:
        mult = p.recovery_output if self.in_recovery else 1.0
        self.industry_output = (self.industry_endowment * p.yield_scale * price
                                * self.resource_health * mult)
        return self.industry_output

    def full_value(self, price: np.ndarray, p: Params) -> np.ndarray:
        return self.industry_endowment * p.yield_scale * price

    def update_resource(self, h: np.ndarray, price: np.ndarray, p: Params) -> None:
        s = self.resource_health
        self.health_prev = s.copy()
        self.abuse_rate = p.abuse_coef * np.maximum(0.0, h - p.h_star)
        regen = p.s_regen * np.maximum(s, p.s_floor) * (1.0 - s)
        loss = (p.s_dep * h + self.abuse_rate) * s
        self.resource_health = np.clip(s + regen - loss, 0.0, 1.0)
        V = self.full_value(price, p)
        tot = float(V.sum())
        self.scarcity_pressure = (float((V * (1.0 - self.resource_health)).sum() / tot)
                                  if tot > 0 else 0.0)

    def hazard(self, backlash, p: Params):
        return p.h_max * sigmoid((backlash - self.collapse_threshold) / p.h_width)

    def update_backlash(self, load: float, shock_eps: float, p: Params) -> None:
        decay = p.b_decay * (1.0 + self.institutional_resilience)
        self.backlash_pressure = max(0.0, (1 - decay) * self.backlash_pressure
                                     + p.gamma * (load + p.w_scar * self.scarcity_pressure)
                                     + p.shock_sd * shock_eps)

    def check_collapse(self, u: float, p: Params) -> bool:
        if u < self.hazard(self.backlash_pressure, p):
            self.backlash_pressure = 0.0
            self.recovery_left = p.recovery_ticks
            self.collapse_count += 1
            return True
        self.recovery_left = max(self.recovery_left - 1, 0)
        return False


@dataclass
class Oligarch:
    """
    Fixed traits
      oligarch_id, idx, home_country (country idx)
      oligarch_type            CIVIL or RULING (ruling => home capture multiplier)
      divestment_propensity in [0,1]  higher = earlier flight/divestment: threshold on B/theta =
                               0.4 + 0.8*(1 - propensity)  [C6: renamed from risk_tolerance]
      industry_preferences (NI,) shares summing to 1; weight allocation choices
    State
      capital                  liquid, deployable
      offshore_capital         safe from seizure, earns offshore_return, one-way in M0
      positions (C,NI)         sunk, seizable stock per (country, industry). Stands in for
                               both industry_investments and illiquid_assets in M0.
      capture (C,NI)           captured fraction of each (country, industry) output
    """
    idx: int
    oligarch_id: str
    home_country: int
    oligarch_type: str
    divestment_propensity: float
    industry_preferences: np.ndarray
    capital: float
    n_countries: int
    offshore_capital: float = 0.0
    positions: Optional[np.ndarray] = None
    capture: Optional[np.ndarray] = None
    #cumulative loss accounting
    seized_total: float = 0.0           #collapse seizure of positions
    cum_home_hit: float = 0.0           #resident liquid hit at home collapse
    cum_forced_liq: float = 0.0         #forced-liquidation fire-sale loss
    cum_divest: float = 0.0             #voluntary divestment fire-sale loss
    cum_flight: float = 0.0             #flight to offshore (transfer)
    t_seized: float = 0.0
    t_home_hit: float = 0.0
    t_forced_liq: float = 0.0
    t_divest: float = 0.0
    t_flight: float = 0.0
    #exit bookkeeping
    initial_wealth: float = 0.0
    initial_active: float = 0.0
    active: bool = True
    exit_tick: Optional[int] = None
    below_count: int = 0
    exit_liq_loss: float = 0.0
    exit_transfer: float = 0.0
    relations: Optional[Relations] = field(default=None, repr=False)

    def __post_init__(self):
        if self.positions is None:
            self.positions = np.zeros((self.n_countries, NI))
        if self.capture is None:
            self.capture = np.zeros((self.n_countries, NI))

    @property
    def is_ruling(self) -> bool:
        return self.oligarch_type == OligarchType.RULING

    @property
    def flight_threshold(self) -> float:
        return 0.4 + 0.8 * (1.0 - self.divestment_propensity)

    @property
    def pref_log(self) -> np.ndarray:
        return np.log(np.maximum(self.industry_preferences * NI, 1e-6))

    @property
    def wealth(self) -> float:
        return self.capital + self.offshore_capital + float(self.positions.sum())

    @property
    def active_capital(self) -> float:
        return self.capital + float(self.positions.sum())

    @property
    def collapse_loss_cum(self) -> float:
        return self.seized_total + self.cum_home_hit

    @property
    def collapse_loss_rel(self) -> float:
        return self.collapse_loss_cum / max(self.initial_active, 1e-12)

    def goodwill_with_state(self) -> np.ndarray:
        return self.relations.S[self.idx]

    def goodwill_with_peers(self) -> np.ndarray:
        return self.relations.G[self.idx]

    def begin_tick(self) -> None:
        self.t_seized = self.t_home_hit = self.t_forced_liq = self.t_divest = 0.0
        self.t_flight = 0.0

    def settle(self, extraction: float, rent: float, p: Params) -> None:
        cost_mult = p.civil_cost_mult if not self.is_ruling else 1.0
        self.capital += extraction + rent - cost_mult * p.op_cost * float(self.positions.sum())
        self.offshore_capital *= 1.0 + p.offshore_return
        if self.capital < 0:
            tot = float(self.positions.sum())
            frac = min(1.0, -self.capital / max(tot * (1 - p.fire_sale_loss), 1e-9))
            liquidated = frac * tot
            loss = liquidated * p.fire_sale_loss
            self.t_forced_liq += loss
            self.cum_forced_liq += loss
            self.capital += liquidated * (1 - p.fire_sale_loss)
            self.positions *= (1.0 - frac)
            self.capital = max(self.capital, 0.0)

    def suffer_collapse(self, c: int, state_goodwill: float, p: Params) -> None:
        exposed = 1.0 if p.foreign_exposed else float(self.home_country == c)
        home_vuln = p.ruling_home_mult if (self.home_country == c and self.is_ruling) else 1.0
        protection = 1.0 - p.zeta_seize * float(np.clip(state_goodwill, 0.0, 1.0))
        frac = np.clip(p.seize_frac * exposed * home_vuln * protection, 0.0, 1.0)
        loss = self.positions[c] * frac
        lost = float(loss.sum())
        self.seized_total += lost
        self.t_seized += lost
        self.positions[c] -= loss
        if self.home_country == c:
            hit = self.capital * p.resident_liquid_hit
            self.capital -= hit
            self.cum_home_hit += hit
            self.t_home_hit += hit
        self.capture[c] = 0.0

    def flee_and_divest(self, ratio: np.ndarray, p: Params) -> None:
        Wc = self.positions.sum(1)
        risk = ((Wc * ratio).sum() + self.capital * ratio[self.home_country]) / max(Wc.sum() + self.capital, 1e-9)
        flight = float(np.clip(p.flight_gain * (risk - self.flight_threshold), 0.0, p.flight_max))
        moved = flight * self.capital
        self.capital -= moved
        self.offshore_capital += moved
        self.cum_flight += moved
        self.t_flight += moved
        dv = np.clip(p.divest_gain * (ratio - self.flight_threshold), 0.0, p.divest_max)
        amt = self.positions * dv[:, None]
        self.positions -= amt
        amt_tot = float(amt.sum())
        self.capital += (1 - p.fire_sale_loss) * amt_tot
        loss = p.fire_sale_loss * amt_tot
        self.cum_divest += loss
        self.t_divest += loss

    def net_attractiveness(self, m_ext: np.ndarray, m_cap_shared: np.ndarray, mult_row: np.ndarray,
                           hazard_row: np.ndarray, partner_row: np.ndarray, p: Params) -> np.ndarray:
        #risk-adjusted marginal return per (country, industry)
        S_row = self.goodwill_with_state()
        base = np.ones(self.n_countries) if p.foreign_exposed else (np.arange(self.n_countries) == self.home_country).astype(float)
        home_vuln = np.where((np.arange(self.n_countries) == self.home_country) & self.is_ruling,
                              p.ruling_home_mult, 1.0)
        exposure = base * home_vuln * (1.0 - p.zeta_seize * np.clip(S_row, 0.0, 1.0))
        cost_mult = p.civil_cost_mult if not self.is_ruling else 1.0
        pull = p.goodwill_pull * (S_row + np.tanh(partner_row))
        return (m_ext + m_cap_shared * mult_row[:, None] - cost_mult * p.op_cost
                - (hazard_row * exposure * p.seize_frac)[:, None] + pull[:, None])

    def deploy(self, net: np.ndarray, p: Params) -> None:
        D = p.deploy_frac * self.capital
        logits = np.where(net > 0, self.pref_log[None, :] + p.logit_lambda * net, -np.inf)
        mx = logits.max()
        if not np.isfinite(mx):
            return
        ex = np.exp(logits - mx)
        frac = ex / ex.sum()
        dep = D * frac
        self.positions += dep
        self.capital -= float(dep.sum())

    def record_wealth(self) -> float:
        return self.wealth

    def exited(self, p: Optional[Params] = None) -> bool:
        return self.exit_tick is not None

    def check_exit(self, t: int, p: Params) -> bool:
        if not self.active:
            return False
        if self.active_capital < p.exit_floor_frac * self.initial_active:
            self.below_count += 1
        else:
            self.below_count = 0
        if self.below_count >= p.exit_window:
            self.leave_stage(t, p)
            return True
        return False

    def leave_stage(self, t: int, p: Params) -> None:
        self.exit_tick = t
        pos = float(self.positions.sum())
        self.exit_liq_loss = pos * p.fire_sale_loss
        self.exit_transfer = self.capital + pos * (1.0 - p.fire_sale_loss)
        self.offshore_capital += self.exit_transfer
        self.capital = 0.0
        self.positions[:] = 0.0
        self.capture[:] = 0.0
        self.active = False


class World:
    def __init__(self, p: Params, seed: int):
        self.p = p
        C = p.n_countries
        O = C * p.oligs_per_country
        self.C, self.O = C, O
        self.noise = Noise(seed, p, O)
        r = self.noise.init

        baseline = r.uniform(0.2, 1.0, C)
        rho = r.uniform(0.2, 1.0, C)
        theta = r.uniform(0.5, 1.0, C)
        endow = np.zeros((C, NI))
        for c in range(C):
            spec = r.choice(NI, size=p.n_specialty, replace=False)
            e = r.uniform(*p.nonspecialty_range, NI)
            e[spec] = r.uniform(*p.specialty_range, p.n_specialty)
            endow[c] = e
        payoff = endow * np.array(p.price_bar)[None, :]
        home = np.repeat(np.arange(C), p.oligs_per_country)
        n_ruling = int(np.floor(p.ruling_frac * O + 1e-9))
        ruling = np.zeros(O, dtype=bool)
        ruling[r.choice(O, size=n_ruling, replace=False)] = True
        capital = baseline[home] * r.uniform(0.5, 1.5, O) * p.capital_scale
        tol = r.uniform(0.0, 1.0, O)
        pref = r.dirichlet(np.full(NI, p.pref_alpha), O)

        home_mask = np.zeros((O, C), dtype=bool)
        home_mask[np.arange(O), home] = True
        self.home, self.home_mask = home, home_mask
        self.relations = Relations.initialize(p, pref, payoff, home, home_mask)

        self.countries: List[Country] = [
            Country(idx=c, name=f"country_{c}", baseline_wealth=float(baseline[c]),
                    institutional_resilience=float(rho[c]), collapse_threshold=float(theta[c]),
                    industry_endowment=endow[c].copy(), payoff_profile=payoff[c].copy(),
                    relations=self.relations)
            for c in range(C)]
        self.oligarchs: List[Oligarch] = []
        for o in range(O):
            ol = Oligarch(idx=o, oligarch_id=f"oligarch_{o}", home_country=int(home[o]),
                          oligarch_type=OligarchType.RULING if ruling[o] else OligarchType.CIVIL,
                          divestment_propensity=float(1.0 - tol[o]), industry_preferences=pref[o].copy(),
                          capital=float(capital[o]), n_countries=C, relations=self.relations)
            self.oligarchs.append(ol)
            self.countries[home[o]].resident_oligarch_ids.append(ol.oligarch_id)

        self.rho = rho
        self.theta = theta
        self.endow = endow
        self.ruling = ruling

        w0 = pref * payoff[home]
        w0 = w0 / np.maximum(w0.sum(1, keepdims=True), 1e-12)
        for o, ol in enumerate(self.oligarchs):
            put = p.init_home_frac * ol.capital
            ol.positions[ol.home_country, :] = put * w0[o]
            ol.capital -= put
            ol.initial_wealth = ol.wealth
            ol.initial_active = ol.capital + float(ol.positions.sum())
        self.write_capture(self.capture_terms(self.stack_positions())[3])

    def stack_positions(self) -> np.ndarray:
        return np.stack([o.positions for o in self.oligarchs])

    def stack_capture(self) -> np.ndarray:
        return np.stack([o.capture for o in self.oligarchs])

    def write_capture(self, cap: np.ndarray) -> None:
        for o, ol in enumerate(self.oligarchs):
            ol.capture = cap[o].copy()

    def capture_multiplier(self, A: np.ndarray):
        p, R = self.p, self.relations
        P = np.tanh(A.sum(2) / p.a_ref)
        partner = R.G @ P
        base = np.where(self.home_mask & self.ruling[:, None], p.ruling_home_mult, 1.0)
        mult = (base * (1.0 - self.rho)[None, :]
                * np.clip(1.0 + p.zeta_cap * R.S, 0.2, None)
                * np.clip(1.0 + p.eta * partner, 0.3, 2.0))
        return mult, partner, P

    def capture_terms(self, A: np.ndarray):
        p = self.p
        mult, partner, P = self.capture_multiplier(A)
        e = mult[:, :, None] * A
        ew = e ** p.tullock_r
        Xeff = e.sum(0)
        K = p.kmax * (1.0 - np.exp(-p.kappa * Xeff))
        cshare = ew / np.maximum(ew.sum(0), 1e-12)[None]
        return mult, partner, P, K[None] * cshare, Xeff

    def embeddedness(self, A: np.ndarray) -> Dict[str, np.ndarray]:
        G = self.relations.G
        P = np.tanh(A.sum(2) / self.p.a_ref)
        Pf = P * (~self.home_mask)
        n = self.O - 1
        W_f = Pf @ P.T
        W_a = P @ P.T
        np.fill_diagonal(W_f, 0.0)
        np.fill_diagonal(W_a, 0.0)
        return dict(
            E_foreign=(G * W_f).sum(1) / n,
            E_all=(G * W_a).sum(1) / n,
            E_pos=(np.clip(G, 0.0, None) * W_f).sum(1) / n,
            E_neg=(np.clip(G, None, 0.0) * W_f).sum(1) / n,
        )

    def step(self):
        raise NotImplementedError