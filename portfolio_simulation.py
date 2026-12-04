import numpy as np
import pandas as pd

SEED, N_PATHS = 2026, 400_000
YEARS = list(range(2027, 2033))

CONTRIB = {
    2027: 300_000,
    2028: 150_000
}

BOND_BUYS = {
    2027: 92_560,
    2028: 50_061,
    2029: 50_523,
    2030: 57_701,
    2031: 54_041,
    2032: 54_031,
    2033: 57_131
}

INFLOWS = {
    2027: 9_590,
    2028: 8_500,
    2029: 11_563,
    2030: 5_818
}

P = dict(
    w=(0.77, 0.23),
    mu=(0.065, 0.087),
    sigma=(0.145, 0.21),
    rho=0.70,
)

SHARE = 0.75
BAND = 0.025
SCENARIOS = [-0.20, -0.10, 0.0, 0.10, 0.20]

TARGET = np.array([
    [48, 80],
    [69, 107],
    [89, 133],
    [110, 160],
    [130, 186]
]) * 1e3


def contribution(pool_2033):
    return SHARE * np.maximum(
        pool_2033 - BOND_BUYS[2033], 0.0
    )


def returns(n, years, p, seed):
    mu = np.array(p["mu"])
    sd = np.array(p["sigma"])

    s2 = np.log1p((sd / (1 + mu)) ** 2)

    chol = np.linalg.cholesky([
        [1, p["rho"]],
        [p["rho"], 1]
    ])

    z = (
        np.random.default_rng(seed)
        .standard_normal((n, years, 2))
        @ chol.T
    )

    return (
        np.exp(np.log1p(mu) - s2 / 2 + np.sqrt(s2) * z)
        @ np.array(p["w"])
    )


def step(pool, years, R):
    for t, y in enumerate(years):
        pool = (
            (pool + CONTRIB.get(y, 0) - BOND_BUYS[y])
            * R[..., t]
            + INFLOWS.get(y, 0)
        )

    return pool


def plan_2031(p=P):
    annual_return = 1 + np.dot(p["w"], p["mu"])

    return step(
        0.0,
        YEARS[:4],
        np.full(4, annual_return)
    )


def simulate(p=P, n=N_PATHS, seed=SEED):
    R = returns(n, len(YEARS), p, seed)

    pool_2031 = step(
        np.zeros(n),
        YEARS[:4],
        R[:, :4]
    )

    pool_2033 = step(
        pool_2031,
        YEARS[4:],
        R[:, 4:]
    )

    return pd.DataFrame({
        "dev": pool_2031 / plan_2031(p) - 1,
        "contrib": contribution(pool_2033),
    })


def scenario_label(s):
    if s == 0:
        return "On plan"

    return f"{abs(s):.0%} {'ahead' if s > 0 else 'behind'}"


def scenario_table(df):
    rows = []

    for s in SCENARIOS:
        c = df.loc[
            (df["dev"] - s).abs() <= BAND,
            "contrib"
        ]

        rows.append((
            scenario_label(s),
            c.quantile(0.10),
            c.median(),
            len(c)
        ))

    return pd.DataFrame(
        rows,
        columns=["scenario", "p10", "median", "paths"]
    )


def rerun_2031(balance, p=P, n=N_PATHS, seed=SEED):
    R = returns(n, 2, p, seed)

    c = contribution(
        step(
            np.full(n, float(balance)),
            YEARS[4:],
            R
        )
    )

    return np.percentile(c, 10), np.median(c)


def calibrate(n=100_000):
    plan = plan_2031()

    # Prepare all five scenario balances simultaneously.
    balances = (
        plan * (1 + np.asarray(SCENARIOS))
    )[:, None]

    best = None

    for dm in np.arange(-0.01, 0.0101, 0.0025):
        for k in np.arange(0.85, 1.151, 0.05):

            q = dict(
                P,
                mu=tuple(np.add(P["mu"], dm)),
                sigma=tuple(np.multiply(P["sigma"], k))
            )

            # Generate returns once per parameter combination.
            R = returns(n, 2, q, SEED)

            # Simulate all five scenarios using broadcasting.
            c = contribution(
                step(balances, YEARS[4:], R)
            )

            sim = np.percentile(
                c, [10, 50], axis=1
            ).T

            rmse = np.sqrt(
                ((sim - TARGET) ** 2).mean()
            )

            if best is None or rmse < best[0]:
                best = (
                    rmse,
                    float(round(dm, 4)),
                    float(round(k, 2))
                )

    return dict(
        rmse=round(best[0]),
        mu_shift=best[1],
        vol_mult=best[2]
    )


def fmt(x):
    return f"${x / 1e3:,.0f}k"


if __name__ == "__main__":
    t = scenario_table(simulate())

    print(
        "| Stocks vs plan on 1 Jan 2031 "
        "| 10th percentile | Median | Paths |"
    )

    print("|---|---|---|---|")

    for r in t.itertuples(index=False):
        print(
            f"| {r.scenario} | {fmt(r.p10)} "
            f"| {fmt(r.median)} | {r.paths:,} |"
        )

    balance = plan_2031()

    print(f"\nPlanned 2031 balance: ${balance:,.2f}")

    print(
        "\nRe-run from $314,427:",
        *map(fmt, rerun_2031(314_427))
    )

    print("Calibration:", calibrate())
