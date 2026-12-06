import os
import torch
import matplotlib.pyplot as plt
from run_experiment import run_experiment
from statistics import mean, median



seeds = [0,1,2]
sources = ["normal", "laplace", "student_t_5", "student_t_3", "cauchy"]
titles = {"normal": "Gaussian", "laplace": "Laplace", "student_t_5": "$t_5$",
          "student_t_3": "$t_3$", "cauchy": "Cauchy"}


# We train one model for each distribution and seed and save the results
def run():
    results = {}
    for d in sources:
        for s in seeds:
            results[(d, s)] = run_experiment(p0=d, dataset="bimodal", dim=2, source_iqr=True,
                                             radius=4.0, seed=s, make_plot=False)
    os.makedirs("results", exist_ok=True)
    torch.save(results, "results/sources.pt")
    return results

def print_table(results):
    print(f"\n{'source':<14}{'D':>8}{'escape %':>10}{'spikes':>12}")
    for d in sources:
        runs = [results[(d,s)] for s in seeds]
        D = mean(r["D"] for r in runs)
        escape = 100 * mean(r["outlier_rate"] for r in runs)
        spikes = median(r["spike_ratio"] for r in runs)
        print(f"{d:<14}{D:>8.3f}{escape:>10.2f}{spikes:>12.1f}")

def make_samples_figure(results, key, filename, seed=0):
    fig, ax = plt.subplots(1, 5, figsize=(10, 2.5), sharex=True, sharey=True)
    for j, d in enumerate(sources):
        r = results[(d, seed)]
        ax[j].scatter(*r["x1_true"].numpy().T, s=1, c="lightgray", rasterized=True)          #(5000, 2) data points
        ax[j].scatter(*r[key].numpy().T, s=1, alpha=0.5, rasterized=True)                    #(5000, 2) generations
        ax[j].add_patch(plt.Circle((0,0), 4, fill=False, ls="--", lw=0.8))
        ax[j].set_xlim(-6,6)
        ax[j].set_ylim(-6,6)
        ax[j].set_xticks([])
        ax[j].set_yticks([])
        ax[j].set_aspect("equal")
        ax[j].set_title(titles[d])
    fig.tight_layout()
    fig.savefig(f"report/sections/images/{filename}.pdf", bbox_inches="tight", dpi=300)

def make_loss_figure(results, seed=0):
    fig, ax = plt.subplots(figsize=(4, 3))
    for d in sources:
        ax.plot(results[(d, seed)]["loss_means"], lw=0.6, label=titles[d])
    ax.set_yscale("log")
    ax.set_xlabel("training step")
    ax.set_ylabel("batch loss")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig("report/sections/images/sources_loss.pdf", bbox_inches="tight", dpi=300)

def print_seed_table(results):
    for d in sources:
        for s in seeds:
            r = results[(d, s)]
            print(f"{titles[d]} & {s} & {r['D']:.2f} & {100 * r['outlier_rate']:.2f} & {r['spike_ratio']:.3g} \\\\")

def make_loss_figure_general(results):
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.6), sharey=True)
    for i, s in enumerate(seeds):
        for d in sources:
            ax[i].plot(results[(d, s)]["loss_means"], lw=0.6, label=titles[d])
        ax[i].set_yscale("log")
        ax[i].set_title(f"seed {s}")
        ax[i].set_xlabel("training step")
    ax[0].set_ylabel("batch loss")
    ax[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig("report/sections/images/sources_loss_seeds.pdf", bbox_inches="tight", dpi=300)


if __name__ == "__main__":
    if os.path.exists("results/sources.pt"):
        results = torch.load("results/sources.pt", weights_only=False)
    else:
        results = run()
    print_table(results)
    print_seed_table(results)
    for s in [1, 2]:
        make_samples_figure(results, "x1_gen", f"sources_generated_seed{s}", seed=s) 
    make_loss_figure(results)
    make_loss_figure_general(results)
    make_samples_figure(results, "x1_euler1", "sources_one_step")
    make_samples_figure(results, "x1_gen", "sources_generated")


            
