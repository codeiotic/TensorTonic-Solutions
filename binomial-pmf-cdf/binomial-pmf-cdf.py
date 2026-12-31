import math

def binomial_pmf_cdf(n: int, p: float, k: int) -> dict:
    """
    Returns a dictionary with pmf and cdf.
    """
    coeff = math.comb(n, k)
    p_x_at_k = coeff * (p ** k) * ((1 - p) ** (n - k))

    p_x_less_than_k = 0.0

    for i in range(k + 1):
        p_x_less_than_k += (math.comb(n, i) * (p ** i) * ((1 - p) ** (n - i)))
        
    return {
        "pmf": p_x_at_k,
        "cdf": p_x_less_than_k,
    }