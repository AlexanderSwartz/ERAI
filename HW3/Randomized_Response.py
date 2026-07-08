# %% [markdown]
# # Homework 3 — Part I: Differential Privacy via Randomized Response
# 
# **COMS W4710: Ethical and Responsible AI**
# 
# This notebook is the coding portion of the privacy homework. You will implement and
# study **randomized response**, the classic *local* differential privacy mechanism, and
# use it to estimate a population rate without ever collecting anyone's true answer.
# 
# **What you will do:**
# 1. Implement the randomized response mechanism (one coin flip per person).
# 2. Implement the debiasing estimator that recovers the true rate from noisy answers.
# 3. Run the mechanism across a range of privacy levels and measure its variability.
# 4. Visualize the privacy–utility tradeoff.
# 5. Interpret what you see.
# 
# **A note on scope.** In lecture you also saw the *Laplace mechanism* and the central
# model of differential privacy (global sensitivity, noise calibration, composition).
# That material is for your understanding and is **not** assessed here or on the exam.
# This notebook stays entirely within randomized response, and everything you need
# to do it is below.
# 
# Estimated time: **1.5–2.5 hours.** The first two parts are short — get them working
# and confirm the provided checks pass, and the rest builds on them.
# 

# %%
import numpy as np
import matplotlib.pyplot as plt
import math


# %% [markdown]
# ## The dataset
# 
# We use a synthetic population of patients, each labeled $1$ (has heart disease) or
# $0$ (does not). Synthetic data keeps the notebook self-contained (no downloads) and
# large enough that the statistical behavior you are asked to observe is clean.
# 
# We treat the **prevalence** — the fraction of patients with heart disease — as the
# sensitive quantity we want to estimate *without* seeing any individual's true status.
# 

# %%
np.random.seed(42)

n_patients   = 10000
disease_rate = 0.30          # true prevalence we will try to recover privately

# 1 = has heart disease, 0 = does not
true_responses = np.random.binomial(1, disease_rate, n_patients)

print(f"{n_patients} patients; true prevalence = {true_responses.mean():.3f}")


# %% [markdown]
# ## The randomized response mechanism (Warner, 1965)
# 
# We want to estimate $f(X) = \frac{1}{n}\sum_i X_i$, the prevalence, where $X_i \in \{0,1\}$.
# Instead of collecting each true $X_i$, every individual reports a **noisy** answer $Y_i$
# produced by a private coin flip:
# 
# 1. Flip a biased coin that lands **heads with probability $p$**.
# 2. **Heads** (prob $p$): report your true value $X_i$.
# 3. **Tails** (prob $1-p$): report the **opposite** of your true value, $1 - X_i$.
# 
# So each reported answer is:
# 
# $$
# Y_i =
# \begin{cases}
# X_i     & \text{with probability } p \\
# 1 - X_i & \text{with probability } 1 - p
# \end{cases}
# $$
# 
# Because a reported "Yes" might be a truthful Yes or a flipped No, no observer can tell
# which — this is the **plausible deniability** that provides privacy.
# 
# ### Privacy guarantee
# 
# This mechanism satisfies $\varepsilon$-differential privacy with
# 
# $$
# \varepsilon = \ln\!\left(\frac{p}{1-p}\right).
# $$
# 
# - As $p \to 0.5$: $\varepsilon \to 0$ — **maximum privacy**. At $p = 0.5$ the answer is
#   an even coin flip, completely independent of the truth.
# - As $p \to 1$:   $\varepsilon \to \infty$ — **no privacy** (everyone answers truthfully).
# 
# We will keep $p > 0.5$ (respondents tell the truth more often than not). You will see
# this tradeoff appear directly in your results.

# %% [markdown]
# ## Question 1 — Implement the mechanism
# 
# Fill in `randomized_response` below. The structure is laid out for you; each `TODO`
# is a single line. Read the hints — they tell you exactly which NumPy call to use.
# 

# %%
def randomized_response(true_responses, p):
    """
    Simulates Warner's randomized response mechanism.

    For each individual:
      - with probability p:   report the true value
      - with probability 1-p: report the OPPOSITE value (1 - x)

    Args:
        true_responses: array of true binary values (0/1), shape (n,)
        p             : probability of answering truthfully (0.5 < p <= 1)

    Returns:
        noisy_responses: array of noisy binary values (0/1), shape (n,)
    """
    n = len(true_responses)

    # TODO: simulate one coin flip per person.
    #   1 = heads (truthful), 0 = tails (flip the answer).
    #   Hint: np.random.binomial(1, p, size=n) gives n draws that are 1 w.p. p.
    coin_flips = np.random.binomial(1, p, size=n)

    # TODO: start with a copy of the true answers.
    #   Hint: true_responses.copy()
    noisy_responses = true_responses.copy()

    # Tails -> report the OPPOSITE value.
    tails_mask = (coin_flips == 0)
    # TODO: set the tails positions to 1 minus the true value there.
    #   Hint: 1 - true_responses[tails_mask]
    noisy_responses[tails_mask] = 1 - true_responses[tails_mask]

    return noisy_responses


# %% [markdown]
# ## Question 2 — Recover the true rate
# 
# The raw mean of the noisy answers is **biased toward 0.5**, because flipping pulls
# both groups toward the middle. We can correct for this exactly, since we know $p$.
# 
# A reported "Yes" comes either from a true-Yes who told the truth (prob $p$) or a
# true-No who got flipped (prob $1-p$). So the observed "Yes" rate is
# 
# $$
# \hat{p}_{\text{obs}} = p\,\pi + (1-p)(1-\pi) = (1-p) + (2p-1)\,\pi,
# $$
# 
# where $\pi$ is the true prevalence. Solving for $\pi$ gives the **debiasing estimator**:
# 
# $$
# \hat{\pi} = \frac{\hat{p}_{\text{obs}} - (1-p)}{2p - 1}.
# $$
# 
# (Note the denominator $2p-1$: it vanishes at $p = 0.5$, which is exactly the setting
# where the answers carry no information and the rate cannot be recovered.)
# 
# Implement this below.

# %%
def estimate_true_rate(noisy_data, p):
    """
    Debiases the noisy "Yes" rate to estimate the true prevalence.

        true_rate_estimate = (observed_rate - (1 - p)) / (2p - 1)

    Args:
        noisy_data: array of noisy 0/1 answers from randomized_response
        p         : the truthfulness probability used to generate them

    Returns:
        estimated_rate: float
    """
    # TODO: observed "Yes" rate = mean of the noisy answers.
    observed_rate = noisy_data.sum() / len(noisy_data)

    # TODO: apply the debiasing formula above.
    estimated_rate = (observed_rate - (1 - p)) / ((2*p - 1))

    return estimated_rate


# %% [markdown]
# **Check.** With $p = 1$ everyone answers truthfully (no privacy), so the estimate
# should recover the true rate exactly. Run the cell — the assertion must pass.

# %%
# Sanity check: p = 1.0 means no noise, so we recover the true rate exactly.
np.random.seed(0)
test_noisy    = randomized_response(true_responses, p=1.0)
test_estimate = estimate_true_rate(test_noisy, p=1.0)

assert abs(test_estimate - true_responses.mean()) < 1e-6, \
    "With p=1.0 the estimate should equal the true rate exactly."

print(f"True rate:      {true_responses.mean():.3f}")
print(f"Estimated rate: {test_estimate:.3f}")
print("Check passed.")


# %% [markdown]
# ## Question 3 — Sweep the privacy level
# 
# Now study how the privacy level affects the estimate. For each value of $p$, run
# **100 independent trials**; in each trial apply the mechanism and record the estimate.
# After the 100 trials, store the mean estimate, the standard deviation of the estimates,
# and the privacy parameter $\varepsilon = \ln(p/(1-p))$.
# 
# We sweep $p$ from 0.6 to 0.95 — all above 0.5, since at $p = 0.5$ the estimator is
# undefined (maximum privacy, no recoverable signal). Fill in the inner loop; use a
# fresh seed each trial so the trials are independent.

# %%
p_values = [0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]   # all > 0.5

mean_estimates = []
std_devs       = []
epsilons       = []

for p in p_values:
    estimates = []
    for seed in range(100):
        np.random.seed(seed)
        # TODO: generate noisy responses for this trial.
        noisy = randomized_response(true_responses, p)
        # TODO: estimate the prevalence from those noisy responses.
        est = estimate_true_rate(noisy, p)
        estimates.append(est)

    estimates = np.array(estimates)

    # TODO: mean of the 100 estimates.
    mean_est = estimates.sum() / len(estimates)
    # TODO: standard deviation of the 100 estimates.
    std_est  = np.std(estimates)
    # TODO: epsilon for this p, using eps = ln(p / (1 - p)).
    eps      = np.log(p / (1 - p))

    mean_estimates.append(mean_est)
    std_devs.append(std_est)
    epsilons.append(eps)

for p, m, s, e in zip(p_values, mean_estimates, std_devs, epsilons):
    print(f"p={p:.2f}  mean={m:.3f}  std={s:.4f}  eps={e:.2f}")


# %% [markdown]
# ## Question 4 — Visualize the privacy–utility tradeoff
# 
# The helper below plots **utility**, measured as $1/\text{variance}$, against the
# truthfulness parameter $p$, annotating each point with its $\varepsilon$. Higher
# utility means a more precise estimate. Call it with your results from Question 3.
# 

# %%
def plot_results(p_values, epsilons, stds):
    """Plots utility (1/variance) vs. truthfulness p, annotated with epsilon."""
    p_values = np.array(p_values, dtype=float)
    epsilons = np.array(epsilons, dtype=float)
    stds     = np.array(stds, dtype=float)

    finite = ~np.isinf(epsilons)
    p_f, eps_f, std_f = p_values[finite], epsilons[finite], stds[finite]

    utility = 1.0 / (std_f**2)

    plt.figure(figsize=(11, 7))
    plt.plot(p_f, utility, 'o-', linewidth=3, markersize=10,
             color='#e74c3c', markeredgecolor='black', markeredgewidth=1)
    plt.xlabel(r'Truthfulness parameter $p$', fontsize=14)
    plt.ylabel(r'Utility  ($1/\sigma^2$)', fontsize=14)
    plt.title('Privacy–Utility Tradeoff in Randomized Response',
              fontsize=15, fontweight='bold')
    plt.grid(True, alpha=0.3)

    for x, u, e in zip(p_f, utility, eps_f):
        plt.annotate(f'ε = {e:.2f}', xy=(x, u), xytext=(0, 12),
                     textcoords='offset points', ha='center', fontsize=9,
                     bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue', alpha=0.7))

    plt.tight_layout()
    plt.show()


# %%
# TODO: call plot_results with your Question 3 results.
plot_results(p_values, epsilons, std_devs)


# %% [markdown]
# ## Question 5 — Interpret
# 
# In 3–5 sentences, answer:
# 
# - What happens to utility ($1/\text{variance}$) as $p$ increases toward 1, and why?
# - How does that relate to the privacy parameter $\varepsilon$ shown at each point?
# - A researcher wants strong privacy (small $\varepsilon$) but a usable estimate.
#   Based on your plot, what is the catch they face, and what is the one lever
#   (besides $p$) they could pull to improve the estimate without weakening privacy?
# 

# %% [markdown]
# **Answer:**
# 
# _Your answer here._
# - Utility increases as p increases towards 1 because a larger p means each answer is more likely to be truthful, which reduces noise and decreases the variance of the estimated true rates.
# - The privacy loss $\varepsilon$ increases as p increases because each response can be inferred as more truthful. This illustrates the tradeoff of increasing utility requiring a sacrifice in privacy.
# - The catch is that a smaller $\varepsilon$ will reduce the utility of the data because it will add noise to the data, increasing variance and making the estimated true rate less accurate. Increasing the sample size will reduce the variance because the law of large numbers dictates that even if individual samples are biased, having more samples will still lead to a more accurate overall estimate.

# %% [markdown]
# 


