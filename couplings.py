import time
import torch


'''Mini-Batch OT'''
@torch.no_grad()
def sinkhorn_assignment(C, eps=0.02, n_iters=50): 
    B = C.shape[0]
    C_norm = C / C.max().clamp(min=1e-8)
    K = torch.exp(-C_norm / eps)
    u = torch.ones(B, device=C.device, dtype=C.dtype) / B
    for _ in range(n_iters):
        v = 1.0 / (B * (K.T @ u).clamp(min=1e-12))
        u = 1.0 / (B * (K @ v).clamp(min=1e-12))
    P = u.unsqueeze(1) * K * v.unsqueeze(0)
    return P.argmax(dim=1)


'''Laguerre cells dual potentials -> semidiscrete OT'''
@torch.no_grad()
def fit_semidiscrete_potentials(Z, p0_name, sample_fn, n_samples=15000, iters=4500, lr=1.5): 
    t0 = time.perf_counter()
    N, dim = Z.shape
    device = Z.device
    v = torch.zeros(N, device=device)

    for k in range(iters):
        x = sample_fn(p0_name, n_samples, dim, device)
        scores = v.unsqueeze(0) - (torch.cdist(x, Z) ** 2)
        j = scores.argmax(dim=1)
        freq = torch.bincount(j, minlength=N).float() / n_samples
        step_lr = lr / (1.0 + k / 300.0)
        v += step_lr * (1.0 / N - freq)

    mass_error = (N * (freq - 1.0 / N).abs().max()).item()
    elapsed = time.perf_counter() - t0
    return v, mass_error, elapsed


'''Sample coupling between two distributions'''
@torch.no_grad()
def sample_coupling(mode, batch_size, dim, p0_name, Z, sample_fn, potentials=None, device="cpu"):
    x0 = sample_fn(p0_name, batch_size, dim, device)

    if mode == "independent":
        idx = torch.randint(0, len(Z), (batch_size,), device=device)
        x1 = Z[idx]

    elif mode == "minibatch_ot":
        idx = torch.randint(0, len(Z), (batch_size,), device=device)
        x1_raw = Z[idx]
        C = torch.cdist(x0, x1_raw) ** 2
        col_ind = sinkhorn_assignment(C, eps=0.02, n_iters=50)
        x1 = x1_raw[col_ind]

    elif mode == "semidiscrete_ot":
        scores = potentials.unsqueeze(0) - (torch.cdist(x0, Z) ** 2)
        j = scores.argmax(dim=1)
        x1 = Z[j]

    else:
        raise ValueError(f"Unknown coupling mode: {mode}")

    return x0, x1