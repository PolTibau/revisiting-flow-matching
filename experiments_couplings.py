import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

import time
import argparse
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



def train_and_evaluate(
    label,
    coupling_mode,
    Z,
    x0_eval,
    x1_true_eval,
    potentials=None,
    prep_time=0.0,
    p0="normal",
    sigma_min=0.0001,
    dim=2,
    steps=4000,
    batch_size=128,
    width=128,
    depth=4,
    lr=1e-3,
    nfe_grid=(1, 2, 4, 8, 16, 50),
    seed=0,
    device="cpu",
):
    torch.manual_seed(seed)

    c_pi = estimate_C_coupling(
        coupling_mode=coupling_mode,
        Z=Z,
        p0_name=p0,
        sample_fn=sample_dist,
        potentials=potentials,
        batch_size=batch_size,
        n_pairs=4096,
        k_neighbors=25,
        n_t=12,
        device=device,
    )

    model = VectorFieldMLP(dim=dim, width=width, depth=depth).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    transport_costs = []

    t_train_start = time.perf_counter()
    for step in range(1, steps + 1):
        optimizer.zero_grad()

        x0, x1 = sample_coupling(
            mode=coupling_mode,
            batch_size=batch_size,
            dim=dim,
            p0_name=p0,
            Z=Z,
            sample_fn=sample_dist,
            potentials=potentials,
            device=device,
        )

        y1 = x1 + sigma_min * torch.randn_like(x1) if sigma_min > 0.0 else x1
        t = torch.rand(batch_size, 1, device=device)
        xt = (1.0 - t) * x0 + t * y1
        ut = y1 - x0

        vt = model(xt, t)
        loss = ((vt - ut) ** 2).sum(dim=-1).mean()
        loss.backward()
        optimizer.step()

        if step > steps - 400:
            transport_costs.append(((x1 - x0) ** 2).sum(dim=-1).mean().item())

    train_time = time.perf_counter() - t_train_start

    model.eval()
    straightness, traj = compute_straightness_and_paths(model, x0_eval[:50], n_steps=100)

    w2_curve = {}
    for nfe in nfe_grid:
        x1_gen = solve_euler(model, x0_eval, n_steps=nfe)
        w2_curve[nfe] = compute_w2(x1_gen, x1_true_eval)

    x1_nfe2 = solve_euler(model, x0_eval, n_steps=2).cpu().numpy()

    return {
        "label": label,
        "transport_cost": float(np.mean(transport_costs)),
        "C_pi": c_pi,
        "straightness": straightness,
        "w2_curve": w2_curve,
        "prep_time": prep_time,
        "train_time": train_time,
        "x1_nfe2": x1_nfe2,
        "traj": traj,
    }


def print_results_table(results):
    print("=" * 102)
    print(f"{'Method':<20} | {'E||X1-X0||^2':<12} | {'C(pi)':<8} | {'Straight.':<9} | {'W2 (NFE=2)':<10} | {'W2 (NFE=50)':<11} | {'Time (s)':<8}")
    print("-" * 102)
    for r in results:
        tot_time = r["prep_time"] + r["train_time"]
        print(
            f"{r['label']:<20} | {r['transport_cost']:<12.4f} | {r['C_pi']:<8.4f} | "
            f"{r['straightness']:<9.4f} | {r['w2_curve'][2]:<10.4f} | {r['w2_curve'][50]:<11.4f} | {tot_time:<8.2f}"
        )
    print("=" * 102)


def save_figures(results, Z, dataset, N_data, nfe_grid, out_dir="last_experiment"):
    os.makedirs(out_dir, exist_ok=True)

    # --- Figura 1: paneles en NFE=2 ---
    Z_np = Z.cpu().numpy()
    fig, axes = plt.subplots(1, len(results), figsize=(4 * len(results), 4.1), dpi=200, squeeze=False)
    axes = axes[0]
    for ax, r in zip(axes, results):
        ax.scatter(Z_np[:, 0], Z_np[:, 1], s=7, c="#222222", alpha=0.32, label="Dataset Z", zorder=1)
        ax.scatter(r["x1_nfe2"][:, 0], r["x1_nfe2"][:, 1], s=6, c="#1f77b4", alpha=0.55, label="Gen (NFE=2)", zorder=2)
        for i in range(18):
            ax.plot(r["traj"][:, i, 0], r["traj"][:, i, 1], color="#d62728", alpha=0.35, linewidth=0.8, zorder=3)
        ax.set_xlim(-4.3, 4.3)
        ax.set_ylim(-4.3, 4.3)
        ax.set_aspect("equal")
        ax.grid(True, linestyle=":", alpha=0.25)
        ax.set_title(f"{r['label']}\nStr={r['straightness']:.3f} | W2@2={r['w2_curve'][2]:.3f}", fontsize=9.5)
    axes[0].legend(loc="upper right", fontsize=7.5, framealpha=0.85)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/{dataset}_N{N_data}_nfe2.pdf")
    plt.close(fig)

    # --- Figura 2: Curva NFE vs W2 ---
    fig, ax = plt.subplots(figsize=(6.8, 4.3), dpi=200)
    for r in results:
        ys = [r["w2_curve"][k] for k in nfe_grid]
        ax.plot(nfe_grid, ys, marker="o", linewidth=1.8, markersize=5, label=r["label"])
    ax.set_xscale("log", base=2)
    ax.set_xticks(nfe_grid)
    ax.set_xticklabels([str(k) for k in nfe_grid])
    ax.set_xlabel("NFE (Euler steps)")
    ax.set_ylabel("Empirical $W_2$ distance")
    ax.set_title(f"Quality vs. NFE | {dataset} (N={N_data})")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/{dataset}_N{N_data}_w2_curve.pdf")
    plt.close(fig)


def run_benchmark(N_data=1024, p0="normal", dim=2, steps=4000, seed=42):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs("last_experiment", exist_ok=True)
    datasets = ["bimodal", "8_gaussians", "two_moons", "checkerboard"]
    nfe_grid = (1, 2, 4, 8, 16, 50)

    for dataset in datasets:
        torch.manual_seed(seed)
        Z = sample_dist(dataset, N_data, dim, device)
        x0_eval = sample_dist(p0, 1500, dim, device)
        x1_true_eval = sample_dist(dataset, 1500, dim, device)

        pot_sd, err_sd, time_sd = fit_semidiscrete_potentials(
            Z, p0_name=p0, sample_fn=sample_dist, n_samples=15000, iters=4500, lr=1.5
        )

        print(f"\n>>> DATASET: {dataset.upper()} (N={N_data}) | SD max cell mass err: {err_sd:.4f}")

        configs = [
            ("Independent", "independent", 128, None, 0.0),
            ("MB-OT (B=16)", "minibatch_ot", 16, None, 0.0),
            ("MB-OT (B=128)", "minibatch_ot", 128, None, 0.0),
            ("SD-OT", "semidiscrete_ot", 128, pot_sd, time_sd),
        ]

        results = []
        for label, mode, b_size, pot, p_time in configs:
            res = train_and_evaluate(
                label=label,
                coupling_mode=mode,
                Z=Z,
                x0_eval=x0_eval,
                x1_true_eval=x1_true_eval,
                potentials=pot,
                prep_time=p_time,
                p0=p0,
                dim=dim,
                steps=steps,
                batch_size=b_size,
                nfe_grid=nfe_grid,
                seed=seed,
                device=device,
            )
            results.append(res)

        print_results_table(results)
        save_figures(results, Z, dataset, N_data, nfe_grid)


def run_custom_experiment(
    dataset="two_moons",
    methods=("independent", "mb16", "mb128", "sd"),
    N_data=1024,
    p0="normal",
    dim=2,
    steps=4000,
    seed=42,
    make_figures=True,
):
    """Personal entry point: one dataset, a chosen subset of couplings (same pipeline as run_benchmark)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    nfe_grid = (1, 2, 4, 8, 16, 50)

    torch.manual_seed(seed)
    Z = sample_dist(dataset, N_data, dim, device)
    x0_eval = sample_dist(p0, 1500, dim, device)
    x1_true_eval = sample_dist(dataset, 1500, dim, device)

    pot_sd, time_sd = None, 0.0
    if "sd" in methods:
        pot_sd, err_sd, time_sd = fit_semidiscrete_potentials(
            Z, p0_name=p0, sample_fn=sample_dist, n_samples=15000, iters=4500, lr=1.5
        )
        print(f"\n>>> DATASET: {dataset.upper()} (N={N_data}) | SD max cell mass err: {err_sd:.4f}")
    else:
        print(f"\n>>> DATASET: {dataset.upper()} (N={N_data})")

    available = {
        "independent": ("Independent", "independent", 128, None, 0.0),
        "mb16": ("MB-OT (B=16)", "minibatch_ot", 16, None, 0.0),
        "mb128": ("MB-OT (B=128)", "minibatch_ot", 128, None, 0.0),
        "sd": ("SD-OT", "semidiscrete_ot", 128, pot_sd, time_sd),
    }

    results = []
    for m in methods:
        label, mode, b_size, pot, p_time = available[m]
        results.append(train_and_evaluate(
            label=label, coupling_mode=mode, Z=Z, x0_eval=x0_eval, x1_true_eval=x1_true_eval,
            potentials=pot, prep_time=p_time, p0=p0, dim=dim, steps=steps, batch_size=b_size,
            nfe_grid=nfe_grid, seed=seed, device=device,
        ))

    print_results_table(results)
    if make_figures:
        save_figures(results, Z, dataset, N_data, nfe_grid)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Part 2: Coupling benchmark (Independent vs. MB-OT vs. SD-OT)")
    parser.add_argument(
        "--mode",
        choices=["benchmark", "custom"],
        default="benchmark",
        help="benchmark: 4 datasets x 4 couplings | custom: one dataset, chosen couplings",
    )
    parser.add_argument("--dataset", default="two_moons")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["independent", "mb16", "mb128", "sd"],
        choices=["independent", "mb16", "mb128", "sd"],
    )
    parser.add_argument("--N", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.mode == "benchmark":
        run_benchmark(N_data=args.N, steps=args.steps, seed=args.seed)
    else:
        run_custom_experiment(
            dataset=args.dataset,
            methods=tuple(args.methods),
            N_data=args.N,
            steps=args.steps,
            seed=args.seed,
        )