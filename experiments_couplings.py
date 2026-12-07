import os
import time
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from distributions import sample_dist
from model import VectorFieldMLP
from solvers import solve_euler
from couplings import fit_semidiscrete_potentials, sample_coupling
from metrics import compute_w2, compute_straightness_and_paths, estimate_C_coupling

# Configuration
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OUT_DIR = "last_experiment"
DATASETS = ["bimodal", "8_gaussians", "two_moons", "checkerboard"]
NFE_GRID = (1, 2, 4, 8, 16, 50)
N_DATA = 1024
DIM = 2
STEPS = 4000
SEED = 42
P0 = "normal"
SIGMA_MIN = 1e-4
LR = 1e-3


def train_and_evaluate(label, mode, batch_size, Z, x0_eval, x1_true, potentials=None, prep_time=0.0):
    torch.manual_seed(SEED)

    c_pi = estimate_C_coupling(
        coupling_mode=mode, Z=Z, p0_name=P0, sample_fn=sample_dist, potentials=potentials,
        batch_size=batch_size, n_pairs=4096, k_neighbors=25, n_t=12, device=DEVICE,
    )

    model = VectorFieldMLP(dim=DIM, width=128, depth=4).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    transport_costs = []

    start = time.perf_counter()
    for step in range(1, STEPS + 1):
        x0, x1 = sample_coupling(
            mode=mode, batch_size=batch_size, dim=DIM, p0_name=P0, Z=Z,
            sample_fn=sample_dist, potentials=potentials, device=DEVICE,
        )
        y1 = x1 + SIGMA_MIN * torch.randn_like(x1)
        t = torch.rand(batch_size, 1, device=DEVICE)
        xt = (1 - t) * x0 + t * y1
        ut = y1 - x0

        loss = ((model(xt, t) - ut) ** 2).sum(dim=-1).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step > STEPS - 400:
            transport_costs.append(((x1 - x0) ** 2).sum(dim=-1).mean().item())
    train_time = time.perf_counter() - start

    model.eval()
    straightness, traj = compute_straightness_and_paths(model, x0_eval[:50], n_steps=100)
    w2 = {nfe: compute_w2(solve_euler(model, x0_eval, n_steps=nfe), x1_true) for nfe in NFE_GRID}
    x1_nfe2 = solve_euler(model, x0_eval, n_steps=2).cpu().numpy()

    return {
        "label": label,
        "transport_cost": float(np.mean(transport_costs)),
        "C_pi": c_pi,
        "straightness": straightness,
        "w2": w2,
        "time": prep_time + train_time,
        "x1_nfe2": x1_nfe2,
        "traj": traj,
    }


def print_table(results):
    print("=" * 100)
    print(f"{'Method':<16} | {'E||X1-X0||^2':<12} | {'C(pi)':<8} | {'Straight.':<9} | "
          f"{'W2 (NFE=2)':<10} | {'W2 (NFE=50)':<11} | {'Time (s)':<8}")
    print("-" * 100)
    for r in results:
        print(f"{r['label']:<16} | {r['transport_cost']:<12.4f} | {r['C_pi']:<8.4f} | "
              f"{r['straightness']:<9.4f} | {r['w2'][2]:<10.4f} | {r['w2'][50]:<11.4f} | {r['time']:<8.2f}")
    print("=" * 100)


def save_figures(results, Z, dataset):
    os.makedirs(OUT_DIR, exist_ok=True)
    Z_np = Z.cpu().numpy()

    # Figure 1: samples and trajectories at NFE=2
    fig, axes = plt.subplots(1, len(results), figsize=(4 * len(results), 4.1), dpi=200, squeeze=False)
    for ax, r in zip(axes[0], results):
        ax.scatter(Z_np[:, 0], Z_np[:, 1], s=7, c="#222222", alpha=0.32, label="Dataset Z")
        ax.scatter(r["x1_nfe2"][:, 0], r["x1_nfe2"][:, 1], s=6, c="#1f77b4", alpha=0.55, label="Gen (NFE=2)")
        for i in range(18):
            ax.plot(r["traj"][:, i, 0], r["traj"][:, i, 1], color="#d62728", alpha=0.35, linewidth=0.8)
        ax.set_xlim(-4.3, 4.3)
        ax.set_ylim(-4.3, 4.3)
        ax.set_aspect("equal")
        ax.grid(True, linestyle=":", alpha=0.25)
        ax.set_title(f"{r['label']}\nStr={r['straightness']:.3f} | W2@2={r['w2'][2]:.3f}", fontsize=9.5)
    axes[0][0].legend(loc="upper right", fontsize=7.5)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/{dataset}_N{N_DATA}_nfe2.pdf")
    plt.close(fig)

    # Figure 2: W2 vs NFE
    fig, ax = plt.subplots(figsize=(6.8, 4.3), dpi=200)
    for r in results:
        ax.plot(NFE_GRID, [r["w2"][k] for k in NFE_GRID], marker="o", label=r["label"])
    ax.set_xscale("log", base=2)
    ax.set_xticks(NFE_GRID)
    ax.set_xticklabels([str(k) for k in NFE_GRID])
    ax.set_xlabel("NFE (Euler steps)")
    ax.set_ylabel("Empirical $W_2$ distance")
    ax.set_title(f"Quality vs. NFE | {dataset} (N={N_DATA})")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/{dataset}_N{N_DATA}_w2_curve.pdf")
    plt.close(fig)


def main():
    for dataset in DATASETS:
        torch.manual_seed(SEED)
        Z = sample_dist(dataset, N_DATA, DIM, DEVICE)
        x0_eval = sample_dist(P0, 1500, DIM, DEVICE)
        x1_true = sample_dist(dataset, 1500, DIM, DEVICE)

        pot_sd, err_sd, time_sd = fit_semidiscrete_potentials(
            Z, p0_name=P0, sample_fn=sample_dist, n_samples=15000, iters=4500, lr=1.5
        )
        print(f"\n>>> DATASET: {dataset.upper()} (N={N_DATA}) | SD max cell mass err: {err_sd:.4f}")

        # (label, coupling mode, batch size, potentials, preprocessing time)
        configs = [
            ("Independent",   "independent",     128, None,   0.0),
            ("MB-OT (B=16)",  "minibatch_ot",    16,  None,   0.0),
            ("MB-OT (B=128)", "minibatch_ot",    128, None,   0.0),
            ("SD-OT",         "semidiscrete_ot", 128, pot_sd, time_sd),
        ]

        results = [
            train_and_evaluate(label, mode, bs, Z, x0_eval, x1_true, pot, prep)
            for label, mode, bs, pot, prep in configs
        ]
        print_table(results)
        save_figures(results, Z, dataset)


if __name__ == "__main__":
    main()