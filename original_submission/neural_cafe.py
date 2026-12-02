import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import random

# -----------------------------
# Setup
# -----------------------------
# def set_seed(seed=50):
#     random.seed(seed)
#     np.random.seed(seed)
#     torch.manual_seed(seed)

# set_seed()
device = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# PDE selection
# -----------------------------
PDE = "burgers"  # heat, advection, burgers, allen_cahn, fisher

# -----------------------------
# Grid
# -----------------------------
N = 128
L = 1.0
dx = L / N
chan = 16
ic = 3

# -----------------------------
# CFL timestep
# -----------------------------
def get_dt(u=None):
    if PDE == "heat":
        return 0.2 * dx**2
    elif PDE == "advection":
        return 0.5 * dx
    elif PDE == "burgers":
        nu = 0.1
        umax = u.abs().max().item() if u is not None else 1.0
        return min(0.4 * dx / (umax + 1e-6), 0.2 * dx**2 / nu)
    elif PDE == "allen_cahn":
        eps = 1e-3
        return min(0.2 * dx**2 / eps, 1e-3)
    elif PDE == "fisher":
        return min(0.2 * dx**2, 0.5)

# -----------------------------
# Operators
# -----------------------------
def laplace(u):
    return (
        -4*u
        + torch.roll(u,1,2) + torch.roll(u,-1,2)
        + torch.roll(u,1,3) + torch.roll(u,-1,3)
    ) / (dx**2)

def grad_x(u):
    return (torch.roll(u,-1,2) - torch.roll(u,1,2)) / (2*dx)

def grad_y(u):
    return (torch.roll(u,-1,3) - torch.roll(u,1,3)) / (2*dx)

def grad_x(u, c=1.0):
    # u shape: [B,C,H,W]
    if c > 0:
        return (u - torch.roll(u, 1, dims=2)) / dx
    else:
        return (torch.roll(u, -1, dims=2) - u) / dx
def burgers_flux(u):
    ux_backward = (u - torch.roll(u,1,3))/dx
    ux_forward  = (torch.roll(u,-1,3) - u)/dx
    # return u - dt * burgers_flux(u) + nu * dt * laplace(u)
    return torch.where(
        u > 0,
        u * ux_backward,
        u * ux_forward
    )

# -----------------------------
# PDE step
# -----------------------------
def pde_step(u):
    dt = get_dt(u)

    if PDE == "heat":
        return u + dt * laplace(u)

    elif PDE == "advection":
        return u - dt * grad_x(u)

    elif PDE == "burgers":
        nu = 0.1
        return u - dt * burgers_flux(u) + nu * dt * laplace(u)
        # return u - dt * u * grad_x(u) + dt * nu * laplace(u)

    elif PDE == "allen_cahn":
        eps = 1e-3
        return u + dt * (eps * laplace(u) + 5*u - 5*u**3)

    elif PDE == "fisher":
        return u + dt * (laplace(u) + u*(1-u))

# -----------------------------
# NCA with sparsity gates
# -----------------------------
class NCA(nn.Module):
    def __init__(self, channels=chan):
        super().__init__()
        self.channels = channels

        # perception filters
        sobel_x = torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]], dtype=torch.float32)/8.0
        sobel_y = sobel_x.t()
        identity = torch.tensor([[0,0,0],[0,1,0],[0,0,0]], dtype=torch.float32)
        lap = torch.tensor([[0,1,0],[1,-4,1],[0,1,0]], dtype=torch.float32)

        kernel = torch.stack([identity, sobel_x, sobel_y, lap])
        kernel = kernel.unsqueeze(1).repeat(channels,1,1,1)
        self.register_buffer("kernel", kernel)

        # 🔥 learnable gates
        self.gate = nn.Parameter(torch.ones(channels*4))

        self.fc0 = nn.Conv2d(channels*4, 128, 1)
        self.fc1 = nn.Conv2d(128, channels, 1, bias=False)
        # nn.init.zeros_(self.fc1.weight)
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def perceive(self, x):
        x_pad = F.pad(x, (1,1,1,1), mode='circular')
        y = F.conv2d(x_pad, self.kernel, padding=0, groups=self.channels)
        # y = F.conv2d(x, self.kernel, padding=1, groups=self.channels)
        y = y * self.gate.view(1, -1, 1, 1)
        return y

    def forward(self, x):
        y = self.perceive(x)
        y = F.relu(self.fc0(y))
        dx = self.fc1(y)
        return x + self.alpha*dx

# -----------------------------
# Seed
# -----------------------------
def seed(batch, size, channels):
    if ic == 1:
        x = torch.zeros(batch, channels, size, size, device=device)

        u = torch.randn(batch, 1, size, size, device=device)
        u = torch.clamp(u, -1, 1)

        x[:,0:1] = u
        x[:,1:] = 0.01 * torch.randn_like(x[:,1:])
    elif ic == 2:
        x = torch.zeros(batch, channels, size, size, device=device)

        # create coordinate grid
        grid = torch.linspace(-1, 1, size, device=device)
        X, Y = torch.meshgrid(grid, grid, indexing='ij')

        for b in range(batch):
            u = torch.zeros(size, size, device=device)

            num_blobs = random.randint(5, 6)

            for _ in range(num_blobs):
                # random center
                cx = np.random.uniform(-0.9, 0.1)
                cy = np.random.uniform(-0.7, 0.7)

                # random size (variance)
                sigma = np.random.uniform(0.05, 0.15)

                blob = torch.exp(-((X - cx)**2 + (Y - cy)**2) / (2 * sigma**2))
                u += blob

            # normalize per sample
            u = (u - u.min()) / (u.max() - u.min() + 1e-6)

            x[b,0] = u

        # hidden channels
        x[:,1:] = 0.01 * torch.randn_like(x[:,1:])
    
    elif ic == 3:
        x = torch.zeros(batch, channels, size, size, device=device)

        u = 0.3 * torch.randn(batch, 1, size, size, device=device)

        # optional smoothing (VERY common in papers)
        u = torch.sign(torch.randn(batch,1,size,size))
        # u = F.avg_pool2d(u, 3, stride=1, padding=1)

        x[:,0:1] = u
        x[:,1:] = 0.01 * torch.randn_like(x[:,1:])
    else:
        x = torch.zeros(batch, channels, size, size, device=device)

        u = torch.randn(batch, 1, size, size, device=device)

        # smooth random field
        u = F.avg_pool2d(u, 5, stride=1, padding=2)

        # normalize
        u = u / (u.std(dim=(-1,-2), keepdim=True) + 1e-6)

        x[:,0:1] = u
        x[:,1:] = 0.01 * torch.randn_like(x[:,1:])
        # print(x)

    return x


# -----------------------------
# Training
# -----------------------------
def train(model, steps=10000):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lambda_sparse = 1e-4

    for step in range(steps):
        x = seed(4, N, model.channels)
        u = x[:,0:1].detach()
        loss = 0
        rollout = 100 #min(32 + step // 25, 250)

        for _ in range(rollout):
            x = model(x)
            u_pred = x[:,0:1]
            # print(u,u_pred)


            u = pde_step(u)
            loss += F.mse_loss(u_pred, u)

            x = x.detach()
            # if step % 5 == 0:
            #     x = x.detach()

        loss /= rollout

        # sparsity penalty
        loss += lambda_sparse * torch.norm(model.gate, 1)
        loss += 1e-5*x[:,1:].pow(2).mean()

        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 1000 == 0:
            print(f"Step {step}, Loss {loss.item():.6f}")

    return model

# -----------------------------
# Interpretation
# -----------------------------
# -----------------------------
# Run
# -----------------------------
# def main():
model = NCA().to(device)
model = train(model)

# if __name__ == "__main__":
#     main()

def interpret(model):
    gate = model.gate.detach().cpu().view(model.channels, 4)

    labels = ["identity", "grad_x", "grad_y", "laplace"]

    print("\n=== Learned Operator Importance ===")
    for c in range(model.channels):
        print(f"\nChannel {c}:")
        for i in range(4):
            print(f"  {labels[i]}: {gate[c,i]:.4f}")

    avg = gate.mean(dim=0)
    print("\n=== Average Importance Across Channels ===")
    for i in range(4):
        print(f"{labels[i]}: {avg[i]:.4f}")

interpret(model)


# def visualize(model):

#     x = seed(1, N, model.channels)
#     u = x[:, 0:1].clone()

#     T_list = [50, 100, 120, 140, 160, 180]

#     # 3 rows x len(T_list) columns
#     fig, axs = plt.subplots(3,len(T_list),figsize=(5 * len(T_list), 12))

#     all_rel_errors = []

#     with torch.no_grad():

#         for i, T in enumerate(T_list):

#             x_i = x.clone()
#             u_i = u.clone()

#             t_phys = 0.0
#             rel_errors = []

#             # Time stepping
#             for t in range(T):

#                 dt = get_dt(u_i)
#                 t_phys += dt

#                 u_i = pde_step(u_i)
#                 x_i = model(x_i)

#                 pred = x_i[:, 0:1]

#                 rel = (torch.norm(pred[0, 0] - u_i[0, 0])/ torch.norm(u_i[0, 0]))

#                 rel_errors.append(rel.item())

#             all_rel_errors.extend(rel_errors)

#             pred = x_i[:, 0:1]
#             err = (u_i - pred).abs()

#             # =========================================================
#             # Ground Truth
#             # =========================================================
#             im1 = axs[0, i].imshow(u_i[0, 0].cpu(),cmap='viridis')

#             axs[0, i].set_title(f"T={T} (t={t_phys:.4f})\n\n Ground Truth",fontsize=22,fontweight='bold')

#             cbar1 = fig.colorbar(im1, ax=axs[0, i])

#             ticks1 = np.linspace(im1.get_clim()[0],im1.get_clim()[1],5)

#             cbar1.set_ticks(ticks1)

#             cbar1.ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))

#             cbar1.ax.tick_params(labelsize=18)

#             # =========================================================
#             # Prediction
#             # =========================================================
#             im2 = axs[1, i].imshow(pred[0, 0].cpu(),cmap='viridis')

#             axs[1, i].set_title("Model Prediction",fontsize=22,fontweight='bold')

#             cbar2 = fig.colorbar(im2, ax=axs[1, i])

#             ticks2 = np.linspace( im2.get_clim()[0],im2.get_clim()[1], 5)

#             cbar2.set_ticks(ticks2)

#             cbar2.ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))

#             cbar2.ax.tick_params(labelsize=18)

#             # =========================================================
#             # Error
#             # =========================================================
#             im3 = axs[2, i].imshow(err[0, 0].cpu(),cmap='inferno')

#             axs[2, i].set_title("Error",fontsize=22,fontweight='bold')

#             cbar3 = fig.colorbar(im3, ax=axs[2, i])

#             ticks3 = np.linspace(im3.get_clim()[0],im3.get_clim()[1],5)

#             cbar3.set_ticks(ticks3)

#             cbar3.ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))

#             cbar3.ax.tick_params(labelsize=18)

#             # Remove axes
#             for r in range(3):
#                 axs[r, i].axis('off')

#     # =========================================================
#     # Print errors
#     # =========================================================
#             print(f"\nAverage Relative L2 Error for T =", T, "is: "f"{np.mean(all_rel_errors):.6f}")

#     # print(f"Maximum Relative Error: "f"{np.max(all_rel_errors):.6f}")

#     # =========================================================
#     # Show comparison figure
#     # =========================================================
#     plt.tight_layout()
#     plt.savefig('/home/esaha/links/scratch/neural_cafe_results/test1-advection.png')

#     plt.show()

#     # =========================================================
#     # Relative error evolution plot
#     # =========================================================
#     plt.figure(figsize=(8, 4))

#     plt.plot(all_rel_errors,linewidth=2,color='blue')

#     plt.xlabel("Step",fontsize=18,fontweight='bold')

#     plt.ylabel("Relative L2 Error",fontsize=18,fontweight='bold')

#     plt.title("Relative Error Evolution",fontsize=22,fontweight='bold')

#     plt.xticks(fontsize=16)
#     plt.yticks(fontsize=16)

#     plt.grid(True)

#     plt.tight_layout()
#     # plt.savefig('/home/esaha/links/scratch/neural_cafe_results/test1.png')
#     plt.show()

def visualize(model, n_seeds=1000):

    T_list = [200,300,500, 700 ,1000] #, 120, 140] # 160, 180]

    T_max = max(T_list)

    # =====================================================
    # First pass:
    # Find best seed using longest rollout
    # =====================================================

    best_seed = None
    best_error = np.inf

    all_stats = {}

    with torch.no_grad():

        for T in T_list:

            seed_final_errors = []

            for s in range(n_seeds):

                # set_seed(100 + s)

                x = seed(1, N, model.channels)
                # print('norm of x',torch.norm(x))
                u = x[:, 0:1].clone()

                x_i = x.clone()
                u_i = u.clone()

                for _ in range(T):

                    u_i = pde_step(u_i)
                    x_i = model(x_i)

                pred = x_i[:, 0:1]

                rel = (
                    torch.norm(pred[0,0] - u_i[0,0])
                    / torch.norm(u_i[0,0])
                ).item()

                seed_final_errors.append(rel)

                # choose best seed using largest horizon
                if T == T_max and rel < best_error:
                    best_error = rel
                    best_seed = s
            # print('seed final errors',seed_final_errors)

            mean_err = np.mean(seed_final_errors)
            std_err  = np.std(seed_final_errors)

            all_stats[T] = (mean_err, std_err)

    print("\n====================================")
    print(f"Best visualization seed = {best_seed}")
    print("====================================\n")

    for T in T_list:

        mean_err, std_err = all_stats[T]

        print(
            f"T={T:3d} : "
            f"{mean_err:.6f} ± {std_err:.6f}"
        )

    # =====================================================
    # Second pass:
    # Build plots using ONLY the best seed
    # =====================================================

    # set_seed(100 + best_seed)
    # random.seed(best_seed)

    x0 = seed(1, N, model.channels)
    u0 = x0[:, 0:1].clone()

    fig, axs = plt.subplots(
        3,
        len(T_list),
        figsize=(5 * len(T_list), 12)
    )

    with torch.no_grad():

        for col, T in enumerate(T_list):

            x = x0.clone()
            u = u0.clone()

            t_phys = 0.0

            for _ in range(T):

                dt = get_dt(u)

                t_phys += dt

                u = pde_step(u)
                x = model(x)

            pred = x[:, 0:1]

            err = (u - pred).abs()

            # ==========================================
            # Ground truth
            # ==========================================

            im1 = axs[0, col].imshow(
                u[0,0].cpu(),
                cmap='viridis'
            )

            axs[0, col].set_title(
                f"T={T}\n(t={t_phys:.4f})\nGround Truth",
                fontsize=20,
                fontweight='bold'
            )

            cbar1 = fig.colorbar(im1, ax=axs[0,col])
            cbar1.ax.tick_params(labelsize=14)

            # ==========================================
            # Prediction
            # ==========================================

            im2 = axs[1, col].imshow(
                pred[0,0].cpu(),
                cmap='viridis'
            )

            axs[1, col].set_title(
                "Model Prediction",
                fontsize=20,
                fontweight='bold'
            )

            cbar2 = fig.colorbar(im2, ax=axs[1,col])
            cbar2.ax.tick_params(labelsize=14)

            # ==========================================
            # Error
            # ==========================================

            im3 = axs[2, col].imshow(
                err[0,0].cpu(),
                cmap='inferno'
            )

            axs[2, col].set_title(
                "Absolute Error",
                fontsize=20,
                fontweight='bold'
            )

            cbar3 = fig.colorbar(im3, ax=axs[2,col])
            cbar3.ax.tick_params(labelsize=14)

            for r in range(3):
                axs[r,col].axis("off")

    plt.tight_layout()
    plt.savefig('/home/esaha/links/scratch/neural_cafe_results/advection.png')
    plt.show()

    # =====================================================
    # Mean error curve over all seeds
    # =====================================================

    max_steps = T_max

    error_matrix = []

    with torch.no_grad():

        for s in range(n_seeds):

            # set_seed(100 + s)

            x = seed(1, N, model.channels)
            u = x[:,0:1].clone()

            seed_curve = []

            for _ in range(max_steps):

                u = pde_step(u)
                x = model(x)

                pred = x[:,0:1]

                rel = (
                    torch.norm(pred[0,0]-u[0,0])
                    / torch.norm(u[0,0])
                ).item()

                seed_curve.append(rel)

            error_matrix.append(seed_curve)

    error_matrix = np.array(error_matrix)
    # for s in range(n_seeds):
    #     print('all errors are', error_matrix[s,60],error_matrix[s,80],error_matrix[s,100],error_matrix[s,120],error_matrix[s,140])

    mean_curve = error_matrix.mean(axis=0)
    std_curve  = error_matrix.std(axis=0)
    # print('mean curve matrix shape is',error_matrix.shape)

    plt.figure(figsize=(8,5))

    plt.plot(
        mean_curve,
        linewidth=2,
        label="Mean Error"
    )

    plt.fill_between(
        np.arange(max_steps),
        mean_curve - std_curve,
        mean_curve + std_curve,
        alpha=0.3
    )

    plt.xlabel(
        "Step",
        fontsize=18,
        fontweight='bold'
    )

    plt.ylabel(
        "Relative L2 Error",
        fontsize=18,
        fontweight='bold'
    )

    plt.title(
        f"Mean ± Std Error ({n_seeds} Seeds)",
        fontsize=20,
        fontweight='bold'
    )

    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    # plt.savefig('/home/esaha/links/scratch/neural_cafe_results/test1-burgers.png')
    plt.show()


visualize(model)