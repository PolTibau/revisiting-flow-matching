import numpy as np
import torch
from couplings import sample_coupling


@torch.no_grad()
def compute_w2(x_gen, x_true, eps=0.01, n_iters=60):
    """Empiric Wasserstein-2 distance between two point clouds using Sinkhorn."""
    C = torch.cdist(x_gen, x_true) ** 2
    scale = C.max().clamp(min=1e-8)
    K = torch.exp(-(C / scale) / eps)
    N = C.shape[0]
    u = torch.ones(N, device=C.device, dtype=C.dtype) / N
    for _ in range(n_iters):
        v = 1.0 / (N * (K.T @ u).clamp(min=1e-12))
        u = 1.0 / (N * (K @ v).clamp(min=1e-12))
    P = u.unsqueeze(1) * K * v.unsqueeze(0)
    return float(torch.sqrt((P * C).sum()).item())


'''Straightness of trajectories and path length'''
@torch.no_grad()
def compute_straightness_and_paths(model, x0, n_steps=100):
    x = x0.clone()
    dt = 1.0 / n_steps
    path_len = torch.zeros(x.shape[0], device=x.device)
    traj = [x.cpu().numpy()]

    for k in range(n_steps):
        t = torch.full((x.shape[0], 1), k * dt, device=x.device, dtype=x.dtype)
        dx = dt * model(x, t)
        path_len += dx.norm(dim=-1)
        x = x + dx
        traj.append(x.cpu().numpy())

    straight_dist = (x - x0).norm(dim=-1).clamp(min=1e-8)
    straightness = (path_len / straight_dist).mean().item()
    return straightness, np.stack(traj, axis=0)


'''Estimate C(pi) = E[||v - E[v|x]||^2] for a coupling pi(x0, x1)'''
@torch.no_grad()
def estimate_C_coupling(
    coupling_mode,
    Z,
    p0_name,
    sample_fn,
    potentials=None,
    batch_size=128,
    n_pairs=4096,
    k_neighbors=25,
    n_t=12,
    device="cpu",
):
    dim = Z.shape[1]
    x0_list, x1_list = [], []
    n_batches = (n_pairs + batch_size - 1) // batch_size

    for _ in range(n_batches):
        bx0, bx1 = sample_coupling(
            mode=coupling_mode,
            batch_size=batch_size,
            dim=dim,
            p0_name=p0_name,
            Z=Z,
            sample_fn=sample_fn,
            potentials=potentials,
            device=device,
        )
        x0_list.append(bx0)
        x1_list.append(bx1)

    x0 = torch.cat(x0_list, dim=0)[:n_pairs]
    x1 = torch.cat(x1_list, dim=0)[:n_pairs]
    velocities = x1 - x0

    t_grid = torch.linspace(0.05, 0.95, n_t, device=device)
    c_values = []

    for t_val in t_grid:
        xt = (1.0 - t_val) * x0 + t_val * x1
        dists = torch.cdist(xt, xt)
        _, knn_idx = dists.topk(k_neighbors + 1, largest=False, dim=1)
        other_idx = knn_idx[:, 1:]

        local_mean_v = velocities[other_idx].mean(dim=1)
        sq_err = ((velocities - local_mean_v) ** 2).sum(dim=-1).mean()
        c_values.append(sq_err.item())

    return float(np.mean(c_values))