import math



def poisson_pmf_cdf(lam: float, k: int) -> dict:
    """
    Returns a dictionary with pmf and cdf.
    """

    def poission_pmf(lam: float, k: int) -> float:
        return math.exp(-lam) * (lam ** k) / math.factorial(k)

    pmf = poission_pmf(lam, k)
    cdf = 0.0

    for i in range(k + 1):
        cdf += poission_pmf(lam, i)

    return {
        "pmf": pmf,
        "cdf": cdf,
    }