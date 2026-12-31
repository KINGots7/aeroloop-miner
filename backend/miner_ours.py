"""Robust affine miner (copy of the starter miner with a new fit). Originally: independent starter miner for the AeroLoop correction subnet.

Runs from a fresh clone with only requirements-subnet.txt installed: no wallet,
database, or other AeroLoop service is needed to answer challenges. The solver
is deliberately simple — a clamped median offset on the subject or model series
— so new miners can replace `fit` and `MODEL` without touching the verifier,
protocol, or authentication boundary.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from typing import Dict, List, Tuple

import httpx
import uvicorn

from aeroloop_subnet.client import query_miner
from aeroloop_subnet.fixtures import build_challenge
from aeroloop_subnet.miner import auth_enabled, create_app
from aeroloop_subnet.protocol import (
    PROTOCOL_VERSION,
    CorrectionChallenge,
    CorrectionResponse,
    commitment_hash,
    with_commitment,
)
from aeroloop_subnet.validator import validate_params

MODEL = "temp3st-robust-affine-v1"
BOUNDS = {
    "scale": (0.5, 3.0), "humidity_coef": (-0.5, 0.5), "wind_coef": (-1.0, 1.0),
    "precip_coef": (-5.0, 5.0), "bias": (-10.0, 10.0),
}
IDENTITY = dict(scale=1.0, humidity_coef=0.0, wind_coef=0.0, precip_coef=0.0, bias=0.0)
# Scale caps chosen on the 19-22 Dec fit window only (leave-one-day-out + rolling
# day-ahead validation): a PM10 slope > 1 learned on clean low-concentration days
# extrapolates badly into humid high-concentration episodes.
SCALE_CAP = {"PM10": 1.0, "PM25": 1.5}
SUBMODELS = (("scale", "bias", "wind_coef"), ("scale", "bias", "humidity_coef"))


def _rows(challenge: CorrectionChallenge) -> List[Tuple[str, float, float, float, float, float]]:
    field = challenge.species.lower() + ("_model" if challenge.synthetic else "_subject")
    rows = []
    for row in challenge.tune:
        value = row.inputs.get(field)
        if (not isinstance(value, (int, float)) or not math.isfinite(value)
                or row.actual is None or not math.isfinite(row.actual)):
            raise ValueError("expected finite subject and reference values")

        def weather(key: str, neutral: float) -> float:
            # Mirror prediction.improved_v2: missing/falsy weather is the neutral value.
            v = row.inputs.get(key)
            return float(v) if isinstance(v, (int, float)) and math.isfinite(v) and v else neutral

        rows.append((str(row.timestamp)[:10], float(value), float(row.actual),
                     weather("humidity", 50.0) - 50.0, weather("wind_speed", 5.0) - 5.0,
                     weather("precipitation", 0.0)))
    return rows


def _columns(rows) -> Dict[str, List[float]]:
    return {"scale": [r[1] for r in rows], "bias": [1.0] * len(rows),
            "humidity_coef": [r[3] for r in rows], "wind_coef": [r[4] for r in rows],
            "precip_coef": [r[5] for r in rows]}


def _solve_linear(a: List[List[float]], b: List[float]) -> List[float]:
    n = len(b)
    m = [a[i][:] + [b[i]] for i in range(n)]
    for i in range(n):
        piv = max(range(i, n), key=lambda r: abs(m[r][i]))
        m[i], m[piv] = m[piv], m[i]
        if abs(m[i][i]) < 1e-12:
            m[i][i] = 1e-12
        for r in range(n):
            if r != i:
                f = m[r][i] / m[i][i]
                for c in range(i, n + 1):
                    m[r][c] -= f * m[i][c]
    return [m[i][n] / m[i][i] for i in range(n)]


def _lad(rows, keys, scale_cap: float, iters: int = 50) -> Dict[str, float]:
    """Bounded least-absolute-deviation fit (IRLS) with a pin-at-bound active set."""
    cols = _columns(rows)
    y = [r[2] for r in rows]
    n = len(rows)
    keys = [k for k in keys if k in ("scale", "bias") or max(cols[k]) - min(cols[k]) > 1e-9]
    bounds = dict(BOUNDS, scale=(BOUNDS["scale"][0], scale_cap))
    fixed: Dict[str, float] = {}
    while True:
        free = [k for k in keys if k not in fixed]
        yr = [y[i] - sum(v * cols[k][i] for k, v in fixed.items()) for i in range(n)]
        w = [1.0] * n
        beta: List[float] = []
        for _ in range(iters):
            a = [[sum(w[i] * cols[p][i] * cols[q][i] for i in range(n)) + (1e-6 if p == q else 0.0)
                  for q in free] for p in free]
            b = [sum(w[i] * cols[p][i] * yr[i] for i in range(n)) for p in free]
            beta = _solve_linear(a, b) if free else []
            res = [yr[i] - sum(beta[j] * cols[free[j]][i] for j in range(len(free))) for i in range(n)]
            w = [1.0 / max(abs(e), 1e-3) for e in res]
        current = dict(zip(free, beta))
        violations = [(max(bounds[k][0] - v, v - bounds[k][1]) / (BOUNDS[k][1] - BOUNDS[k][0]), k)
                      for k, v in current.items() if not bounds[k][0] <= v <= bounds[k][1]]
        if not violations:
            return {**IDENTITY, **fixed, **current}
        _, k = max(violations)
        fixed[k] = bounds[k][0] if current[k] < bounds[k][0] else bounds[k][1]


def _ensemble(rows, scale_cap: float) -> Dict[str, float]:
    fits = [_lad(rows, keys, scale_cap) for keys in SUBMODELS]
    return {k: max(BOUNDS[k][0], min(BOUNDS[k][1], sum(f[k] for f in fits) / len(fits))) for k in IDENTITY}


def _mae(params: Dict[str, float], rows) -> float:
    return sum(abs(params["scale"] * r[1] + params["humidity_coef"] * r[3] + params["wind_coef"] * r[4]
                   + params["precip_coef"] * r[5] + params["bias"] - r[2]) for r in rows) / len(rows)


def fit(challenge: CorrectionChallenge) -> Dict[str, float]:
    """Average of two bounded LAD fits (scale+bias+wind, scale+bias+humidity).

    Guard: leave-one-UTC-day-out inside the tune rows; if the ensemble does not
    beat the raw sensor on average, return identity (never worse than raw).
    """
    rows = _rows(challenge)
    cap = SCALE_CAP.get(challenge.species, 1.5)
    days = sorted({r[0] for r in rows})
    gains = []
    for day in days:
        held = [r for r in rows if r[0] == day]
        rest = [r for r in rows if r[0] != day]
        if len(held) >= 6 and len(rest) >= 24:
            gains.append(_mae(IDENTITY, held) - _mae(_ensemble(rest, cap), held))
    if not gains or sum(gains) / len(gains) <= 0.0:
        return dict(IDENTITY)
    return _ensemble(rows, cap)


def solve(challenge: CorrectionChallenge) -> CorrectionResponse:
    if challenge.protocol_version != PROTOCOL_VERSION:
        raise ValueError("unsupported protocol version")
    params = fit(challenge)
    errors = validate_params(params)
    if errors:
        raise ValueError("; ".join(errors))
    return with_commitment(CorrectionResponse(
        challenge_id=challenge.challenge_id,
        params=params,
        model=MODEL,
    ))


def trusted_validators() -> list[str]:
    return [v.strip() for v in os.getenv("AEROLOOP_TRUSTED_VALIDATORS", "").split(",") if v.strip()]


def serve(args: argparse.Namespace) -> None:
    host = "127.0.0.1"
    if args.public:
        if not auth_enabled():
            raise SystemExit("--public requires AEROLOOP_SUBNET_AUTH=1 signed-request verification")
        if not os.getenv("AEROLOOP_MINER_HOTKEY", "").strip():
            raise SystemExit("--public requires a non-blank AEROLOOP_MINER_HOTKEY")
        if not trusted_validators():
            raise SystemExit("--public requires at least one AEROLOOP_TRUSTED_VALIDATORS hotkey")
        host = "0.0.0.0"
    app = create_app(solver=solve, strategy_name=MODEL)
    uvicorn.run(app, host=host, port=args.port)


def check() -> None:
    """Exercise the solver against the synthetic fixture over ASGI transport."""
    if auth_enabled():
        raise SystemExit("Run the offline check with AEROLOOP_SUBNET_AUTH=0 in this process only")
    challenge, _ = build_challenge()
    app = create_app(solver=solve, strategy_name=MODEL)
    response, latency_ms = asyncio.run(query_miner(
        "http://starter",
        challenge,
        transport=httpx.ASGITransport(app=app),
    ))
    if response.challenge_id != challenge.challenge_id:
        raise SystemExit("response challenge_id mismatch")
    if response.commitment_sha256 != commitment_hash(response):
        raise SystemExit("response commitment does not match canonical payload")
    print(json.dumps({
        "status": "ok",
        "model": response.model,
        "challenge_id": challenge.challenge_id,
        "synthetic": challenge.synthetic,
        "tune_rows": len(challenge.tune),
        "params": response.params,
        "commitment_sha256": response.commitment_sha256,
        "latency_ms": latency_ms,
    }, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="run an offline self-check and exit")
    parser.add_argument("--port", type=int, default=8917)
    parser.add_argument(
        "--public",
        action="store_true",
        help="bind 0.0.0.0; requires AEROLOOP_SUBNET_AUTH plus hotkey/trusted-validator config",
    )
    args = parser.parse_args()
    if args.check:
        check()
        return
    serve(args)


if __name__ == "__main__":
    main()
