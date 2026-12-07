import os
import torch
import matplotlib.pyplot as plt

from distributions import sample_dist, sample_source
from model import VectorFieldMLP
from solvers import solve_euler, solve_midpoint


def sample_time(batch_size, device, schedule="uniform", beta_alpha=3.0, beta_beta=1.0):
    if schedule == "uniform":
        return torch.rand(batch_size, 1, device=device)
    elif schedule == "beta":
        return torch.distributions.Beta(beta_alpha, beta_beta).sample((batch_size, 1)).to(device)


def run_experiment(
    p0="normal",              # Starting noise distribution p0
    dataset="bounded_ball",   # Synthetic dataset distribution q(x1)
    p1_cond="dirac",          # Conditional blob shape p1(. | x1)
    sigma_min=0.0,            # Spread of p1(. | x1); 0.0 means Dirac at x1
    dim=1,                    # Dimension (1 or 2 for built-in plots)
    time_schedule="uniform",  # "uniform" or "beta"
    beta_alpha=3.0,
    beta_beta=1.0,
    solver="euler",           # "euler" or "midpoint"
    nfe=100,                  # Total network evaluations at inference
    steps=3000,
    batch_size=256,
    width=128,
    depth=4,
    lr=1e-3,
    radius=3.0,               # Threshold R for tail escape P(||x|| > R)
    seed=0,
    source_iqr=False,         # If True, rescale p0 to the iqr of N(0,1)
    make_plot=True,           
):
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    sample_p0 = sample_source if source_iqr else sample_dist
    model = VectorFieldMLP(dim=dim, width=width, depth=depth).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    loss_means = []
    loss_vars = []

    print(f"\n=== p0={p0} | q={dataset} | p1_cond={p1_cond} (sigma={sigma_min}) | t={time_schedule} ===")

    #Training
    for step in range(1, steps + 1):
        optimizer.zero_grad()

        x0 = sample_p0(p0, batch_size, dim, device)
        x1 = sample_dist(dataset, batch_size, dim, device)

        if p1_cond == "dirac" or sigma_min == 0.0:
            y1 = x1
        else:
            y1 = x1 + sigma_min * sample_dist(p1_cond, batch_size, dim, device)

        t = sample_time(batch_size, device, time_schedule, beta_alpha, beta_beta)
        xt = (1.0 - t) * x0 + t * y1
        ut = y1 - x0

        vt = model(xt, t)
        per_sample_loss = ((vt - ut) ** 2).sum(dim=-1)

        loss = per_sample_loss.mean()
        loss.backward()
        optimizer.step()

        loss_means.append(loss.item())
        loss_vars.append(per_sample_loss.var().item())

        if step % 500 == 0:
            print(f"Step {step:5d} | mean loss: {loss.item():10.4f} | loss var: {loss_vars[-1]:12.4f}")

    #  Diagnostics & Sampling
    model.eval()
    n_test = 5000
    x0_test = sample_p0(p0, n_test, dim, device)
    x1_true = sample_dist(dataset, n_test, dim, device)
    mean_x1 = x1_true.mean(dim=0, keepdim=True)

    with torch.no_grad():
        t0 = torch.zeros((n_test, 1), device=device)
        v0 = model(x0_test, t0)
        D_metric = (x0_test - mean_x1 + v0).norm(dim=-1).median().item()

    x1_euler1 = solve_euler(model, x0_test, n_steps=1)

    if solver == "euler":
        x1_gen = solve_euler(model, x0_test, n_steps=nfe)
    elif solver == "midpoint":
        x1_gen = solve_midpoint(model, x0_test, n_steps=max(1, nfe // 2))

    outlier_rate = (x1_gen.norm(dim=-1) > radius).float().mean().item()
    last = torch.tensor(loss_means[-(steps // 3):])
    spike_ratio = (last.max() / last.median()).item()

    results = {
        "x1_true": x1_true.cpu(),
        "x1_gen": x1_gen.cpu(),
        "x1_euler1": x1_euler1.cpu(),
        "loss_means": loss_means,
        "loss_vars": loss_vars,
        "D": D_metric,
        "outlier_rate": outlier_rate,
        "spike_ratio": spike_ratio
    }
    return results


if __name__ == "__main__":
    results = run_experiment()
