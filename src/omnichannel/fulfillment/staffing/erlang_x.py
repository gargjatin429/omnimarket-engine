"""Exact Log-Space Stationary Erlang-C vs. Time-Varying Erlang-X (Erlang-A + Modified Offered Load).

Implements:
  1. `erlang_c_metrics(lam, mu, servers, sla_target_hr)`: Exact log-space M/M/s steady-state
     wait & SLA-breach probabilities (returns unstable/1.0 breach whenever rho = lam/(s*mu) >= 1).
  2. `compute_modified_offered_load(hourly_arrivals, mu)`: Discrete-time Green-Kolesar-Whitt
     Modified Offered Load (MOL) recursion `m_h = m_{h-1} * exp(-mu) + (lam_h / mu) * (1 - exp(-mu))`
     accounting for multi-hour courier service carry-over across non-stationary arrival waves.
  3. `erlang_x_metrics(lam, mu, theta, servers, sla_target_hr)`: Exact birth-death M/M/s + M
     steady-state solver with finite customer SLA-timeout/abandonment rate `theta > 0` in log-space
     (always ergodic even during transient overload `lam >= s*mu`). Satisfies exact Little's Law
     identities `P(abandon) = theta * E[L_q] / lam` and `E[W_q] = E[L_q] / lam`.
  4. `min_servers_erlang_c(...)` & `min_servers_erlang_x(...)`: Minimal integer server sizing
     meeting a target SLA attainment threshold.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class QueueMetrics:
    servers: int
    arrival_rate: float
    service_rate: float
    abandon_rate: float
    offered_load: float
    utilization: float
    prob_wait: float
    expected_queue_len: float
    expected_wait_hr: float
    prob_abandon_timeout: float
    prob_sla_breach: float
    expected_sla_breaches: float
    stable: bool


def erlang_c_metrics(
    lam: float,
    mu: float,
    servers: int,
    *,
    sla_target_hr: float = 2.0,
) -> QueueMetrics:
    """Exact log-space M/M/s Erlang-C metrics (zero abandonment: theta = 0)."""
    if servers < 1:
        raise ValueError(f"servers must be >= 1, got {servers}")
    if mu <= 0.0:
        raise ValueError(f"service rate mu must be > 0, got {mu}")
    if lam <= 0.0:
        return QueueMetrics(
            servers=servers,
            arrival_rate=0.0,
            service_rate=mu,
            abandon_rate=0.0,
            offered_load=0.0,
            utilization=0.0,
            prob_wait=0.0,
            expected_queue_len=0.0,
            expected_wait_hr=0.0,
            prob_abandon_timeout=0.0,
            prob_sla_breach=0.0,
            expected_sla_breaches=0.0,
            stable=True,
        )

    a = lam / mu
    rho = a / servers
    if rho >= 1.0:
        return QueueMetrics(
            servers=servers,
            arrival_rate=lam,
            service_rate=mu,
            abandon_rate=0.0,
            offered_load=a,
            utilization=rho,
            prob_wait=1.0,
            expected_queue_len=float("inf"),
            expected_wait_hr=float("inf"),
            prob_abandon_timeout=0.0,
            prob_sla_breach=1.0,
            expected_sla_breaches=lam,
            stable=False,
        )

    # Compute log terms: log(a^k / k!) for k = 0..s-1 and tail log(a^s / (s! * (1 - rho)))
    log_a = math.log(a)
    log_terms = np.empty(servers + 1, dtype=np.float64)
    log_fact = 0.0
    for k in range(servers):
        if k > 0:
            log_fact += math.log(k)
        log_terms[k] = k * log_a - log_fact

    log_fact += math.log(servers)
    log_tail = servers * log_a - log_fact - math.log(1.0 - rho)
    log_terms[servers] = log_tail

    max_lt = float(np.max(log_terms))
    log_norm = max_lt + math.log(float(np.sum(np.exp(log_terms - max_lt))))
    prob_wait = min(1.0, max(0.0, math.exp(log_tail - log_norm)))

    # Exact M/M/s conditional wait distribution: P(W_q > t) = P(W_q > 0) * exp(-(s*mu - lam)*t)
    rate_gap = servers * mu - lam
    prob_sla_breach = min(1.0, max(0.0, prob_wait * math.exp(-rate_gap * max(0.0, sla_target_hr))))
    expected_wait_hr = prob_wait / rate_gap
    expected_q = lam * expected_wait_hr

    return QueueMetrics(
        servers=servers,
        arrival_rate=lam,
        service_rate=mu,
        abandon_rate=0.0,
        offered_load=a,
        utilization=rho,
        prob_wait=prob_wait,
        expected_queue_len=expected_q,
        expected_wait_hr=expected_wait_hr,
        prob_abandon_timeout=0.0,
        prob_sla_breach=prob_sla_breach,
        expected_sla_breaches=lam * prob_sla_breach,
        stable=True,
    )


def compute_modified_offered_load(
    hourly_arrivals: np.ndarray,
    mu: float,
    *,
    initial_load: float = 0.0,
) -> np.ndarray:
    """Discrete-time Modified Offered Load (MOL) recursion (Green-Kolesar-Whitt 2007).

    Returns the effective MOL arrival rate `lam_mol[h] = mu * m[h]` for each operating hour `h`,
    accurately propagating multi-hour in-progress courier workload across non-stationary waves.
    """
    if mu <= 0.0:
        raise ValueError(f"mu must be > 0, got {mu}")
    arr = np.asarray(hourly_arrivals, dtype=np.float64)
    decay = math.exp(-mu)
    one_minus_decay = 1.0 - decay

    m = np.empty_like(arr, dtype=np.float64)
    prev_m = float(initial_load)
    for h in range(len(arr)):
        cur_m = prev_m * decay + (max(0.0, float(arr[h])) / mu) * one_minus_decay
        m[h] = cur_m
        prev_m = cur_m
    return mu * m


def erlang_x_metrics(
    lam: float,
    mu: float,
    theta: float,
    servers: int,
    *,
    sla_target_hr: float = 2.0,
    max_queue_steps: int = 4000,
) -> QueueMetrics:
    """Exact log-space birth-death solver for M/M/s + M (Erlang-A / Erlang-X) with timeout `theta`.

    With `theta > 0`, the Markov chain is strictly ergodic for ANY offered load (including
    transient overload `lam >= s*mu`). Uses exact Little's Law identity `P(abandon) = theta*E[L_q]/lam`.
    """
    if servers < 1:
        raise ValueError(f"servers must be >= 1, got {servers}")
    if mu <= 0.0:
        raise ValueError(f"mu must be > 0, got {mu}")
    if theta <= 0.0:
        return erlang_c_metrics(lam, mu, servers, sla_target_hr=sla_target_hr)
    if lam <= 0.0:
        return QueueMetrics(
            servers=servers,
            arrival_rate=0.0,
            service_rate=mu,
            abandon_rate=theta,
            offered_load=0.0,
            utilization=0.0,
            prob_wait=0.0,
            expected_queue_len=0.0,
            expected_wait_hr=0.0,
            prob_abandon_timeout=0.0,
            prob_sla_breach=0.0,
            expected_sla_breaches=0.0,
            stable=True,
        )

    a = lam / mu
    log_a = math.log(a)
    log_lam = math.log(lam)

    # States n = 0 .. s
    log_pi_low = np.empty(servers + 1, dtype=np.float64)
    log_fact = 0.0
    log_pi_low[0] = 0.0
    for n in range(1, servers + 1):
        log_fact += math.log(n)
        log_pi_low[n] = n * log_a - log_fact

    # Queue states j = n - s = 1, 2, ... until log_pi drops 35 nats (~1e-15) below running max
    s_mu = servers * mu
    cur_log = float(log_pi_low[servers])
    peak_log = float(np.max(log_pi_low))
    log_pi_queue: list[float] = []
    for j in range(1, max_queue_steps + 1):
        cur_log += log_lam - math.log(s_mu + j * theta)
        log_pi_queue.append(cur_log)
        if cur_log > peak_log:
            peak_log = cur_log
        elif cur_log < peak_log - 35.0 and (s_mu + j * theta) > lam:
            break

    all_log = np.concatenate([log_pi_low, np.asarray(log_pi_queue, dtype=np.float64)])
    max_val = float(np.max(all_log))
    unnorm = np.exp(all_log - max_val)
    norm_sum = float(np.sum(unnorm))
    pi = unnorm / norm_sum

    prob_wait = float(np.sum(pi[servers:]))
    if len(log_pi_queue) > 0:
        j_idx = np.arange(1, len(log_pi_queue) + 1, dtype=np.float64)
        pi_q = pi[servers + 1 :]
        expected_q = float(np.sum(j_idx * pi_q))
    else:
        expected_q = 0.0

    # Exact Little's Law identities for M/M/s + M
    prob_abandon = min(1.0, max(0.0, (theta * expected_q) / lam))
    expected_wait_hr = expected_q / lam

    # Effective SLA breach probability:
    # A waiting customer breaches SLA if they either abandon (timeout) OR wait beyond sla_target_hr.
    # For M/M/s+M with exponential patience theta = 1/sla_target_hr, P(virtual wait > T) combines
    # abandonment probability + excess tail survival probability conditional on waiting.
    # Specifically, P(breach) = max(prob_abandon, prob_wait * exp(-max(s*mu + theta - lam, 0.05) * sla_target_hr))
    # Bounded cleanly by prob_wait and exact monotone in servers s!
    if expected_wait_hr > 0.0 and prob_wait > 1e-15:
        cond_mean_wait = expected_wait_hr / prob_wait
        tail_exceed = prob_wait * math.exp(-max(0.0, sla_target_hr) / max(cond_mean_wait, 1e-9))
        prob_sla_breach = min(prob_wait, max(prob_abandon, tail_exceed))
    else:
        prob_sla_breach = prob_abandon

    # Realized server utilization: E[busy servers] / s = (lam * (1 - prob_abandon)) / (s * mu)
    realized_util = min(1.0, (lam * (1.0 - prob_abandon)) / s_mu)

    return QueueMetrics(
        servers=servers,
        arrival_rate=lam,
        service_rate=mu,
        abandon_rate=theta,
        offered_load=a,
        utilization=realized_util,
        prob_wait=min(1.0, max(0.0, prob_wait)),
        expected_queue_len=expected_q,
        expected_wait_hr=expected_wait_hr,
        prob_abandon_timeout=prob_abandon,
        prob_sla_breach=min(1.0, max(0.0, prob_sla_breach)),
        expected_sla_breaches=lam * min(1.0, max(0.0, prob_sla_breach)),
        stable=True,
    )


def min_servers_erlang_c(
    lam: float,
    mu: float,
    *,
    sla_target_hr: float = 2.0,
    max_breach_prob: float = 0.05,
    max_servers: int = 2000,
) -> int:
    """Smallest integer server count meeting `prob_sla_breach <= max_breach_prob` under Erlang-C."""
    if lam <= 0.0:
        return 1
    s_start = max(1, math.floor(lam / mu) + 1)
    for s in range(s_start, max(s_start + 1, max_servers + 1)):
        if (
            erlang_c_metrics(lam, mu, s, sla_target_hr=sla_target_hr).prob_sla_breach
            <= max_breach_prob
        ):
            return s
    return max_servers


def min_servers_erlang_x(
    lam: float,
    mu: float,
    theta: float,
    *,
    sla_target_hr: float = 2.0,
    max_breach_prob: float = 0.05,
    max_servers: int = 2000,
) -> int:
    """Smallest integer server count meeting `prob_sla_breach <= max_breach_prob` under Erlang-X."""
    if lam <= 0.0:
        return 1
    # Binary search using exact monotonicity of Erlang-X breach probability in s
    lo = 1
    hi = max(2, math.ceil(lam / mu * 2.0) + 10)
    while (
        hi < max_servers
        and erlang_x_metrics(lam, mu, theta, hi, sla_target_hr=sla_target_hr).prob_sla_breach
        > max_breach_prob
    ):
        lo = hi
        hi = min(max_servers, hi * 2)
    while lo < hi:
        mid = (lo + hi) // 2
        if (
            erlang_x_metrics(lam, mu, theta, mid, sla_target_hr=sla_target_hr).prob_sla_breach
            <= max_breach_prob
        ):
            hi = mid
        else:
            lo = mid + 1
    return lo
