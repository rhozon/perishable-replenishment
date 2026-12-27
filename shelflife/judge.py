"""Ways of scoring the same policies, with and without knowing true demand."""


def cost(run, ratio, days=None):
    """Lost sales and waste per 100 units of demand, in units of one wasted item.

    On a backtest run `demand` holds logged sales, so the same formula gives the usual
    offline score. `days` restricts the score, for example to days without a stockout.
    """
    lost, waste, demand = run.demand - run.sales, run.waste, run.demand
    if days is not None:
        lost, waste, demand = lost * days, waste * days, demand * days
    return float(100.0 * (ratio * lost.sum() + waste.sum()) / demand.sum())


def recorded_margin(run, ratio):
    """What a store can compute after trying a policy: margin of recorded sales minus waste."""
    return float(ratio * run.sales.sum() - run.waste.sum())


def summary(run, ratio):
    demand = run.demand.sum()
    return {"cost": cost(run, ratio),
            "lost": float(100.0 * (run.demand - run.sales).sum() / demand),
            "waste": float(100.0 * run.waste.sum() / demand),
            "days_short": float(100.0 * (run.sales < run.demand).mean())}


def by_series(run, ratio):
    return ratio * (run.demand - run.sales).sum(1) + run.waste.sum(1)


def rank(costs):
    """Policies from best to worst."""
    return sorted(costs, key=costs.get)


def regret(judge, truth):
    """Extra true cost, in %, of picking the policy a judge prefers."""
    return 100.0 * (truth[rank(judge)[0]] / truth[rank(truth)[0]] - 1.0)
