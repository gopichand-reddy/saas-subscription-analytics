"""Evaluate a two-variant conversion experiment."""
from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class ABResult:
    control_n: int
    treatment_n: int
    control_rate: float
    treatment_rate: float
    lift: float
    ci_low: float
    ci_high: float
    p_value: float
    srm_p_value: float
    minimum_detectable_effect: float
    ticket_diff_p_value: float

    @property
    def decision(self):
        if self.srm_p_value < 0.001:
            return "Invalid: the traffic split does not match the 50/50 design"
        if self.p_value >= 0.05:
            return "Inconclusive: keep the control"
        if self.lift < 0:
            return "Do not ship: conversion fell"
        if self.ticket_diff_p_value < 0.05:
            return "Review: conversion rose but support tickets changed"
        return "Ship: conversion rose and support tickets did not change significantly"


def two_proportion_test(x1, n1, x2, n2, alpha=0.05):
    """Pooled z-test for p2 - p1, with an unpooled confidence interval."""
    p1, p2 = x1 / n1, x2 / n2
    pooled = (x1 + x2) / (n1 + n2)
    se_null = np.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2))
    p_value = 2 * stats.norm.sf(abs((p2 - p1) / se_null)) if se_null else 1.0
    margin = stats.norm.ppf(1 - alpha / 2) * np.sqrt(
        p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return p2 - p1, p2 - p1 - margin, p2 - p1 + margin, p_value


def minimum_detectable_effect(rate, n1, n2, alpha=0.05, power=0.8):
    """Approximate absolute lift this sample size would detect with the given power."""
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return z * np.sqrt(rate * (1 - rate) * (1 / n1 + 1 / n2))


def evaluate(df, control="control", treatment="guided"):
    a, b = df[df["variant"] == control], df[df["variant"] == treatment]
    lift, low, high, p = two_proportion_test(
        a["converted"].sum(), len(a), b["converted"].sum(), len(b))
    return ABResult(
        control_n=len(a),
        treatment_n=len(b),
        control_rate=a["converted"].mean(),
        treatment_rate=b["converted"].mean(),
        lift=lift,
        ci_low=low,
        ci_high=high,
        p_value=p,
        srm_p_value=stats.chisquare([len(a), len(b)]).pvalue,
        minimum_detectable_effect=minimum_detectable_effect(
            a["converted"].mean(), len(a), len(b)),
        ticket_diff_p_value=stats.ttest_ind(
            a["support_tickets"], b["support_tickets"], equal_var=False).pvalue,
    )
