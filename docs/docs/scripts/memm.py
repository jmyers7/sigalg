"""Compute a minimal-entropy martingale measure over trinomial trees and price a bull spread."""

import numpy as np
import sigalg as sa

S_0, u, m, d, p_u, p_d, r, K_1, K_2 = (
    100,
    1.1,
    1.0,
    0.9,
    0.55,
    0.20,
    0.05,
    100,
    110,
)
T = sa.Time.discrete(length=3)

S = sa.TrinomialPricingModel.generate(
    initial_price=S_0,
    up_factor=u,
    middle_factor=m,
    down_factor=d,
    up_prob=p_u,
    down_prob=p_d,
    risk_free_rate=r,
    mode="enum",
    index=T,
)

call_1 = sa.Claim.european_option(  # (1)!
    model=S, strike=K_1, option_type="call", name="call_1"
)
call_2 = sa.Claim.european_option(  # (2)!
    model=S, strike=K_2, option_type="call", name="call_2"
)
spread = (call_1 - call_2).with_name("spread")  # (3)!

thetas = np.linspace(start=0.01, stop=0.99)  # (4)!
P = S.prob_measure  # (5)!

min_div = np.inf

for theta in thetas:  # (6)!
    Q = S.emm(theta)
    divergence = Q.divergence(P)
    if divergence <= min_div:
        min_div = divergence
        min_theta = theta

print(S.price(spread, theta=min_theta))  # (7)!
