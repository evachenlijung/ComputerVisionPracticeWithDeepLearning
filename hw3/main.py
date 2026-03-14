import os
import math
from datetime import datetime

import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
import argparse


#  Sinusoidal time embedding
def sinusoidal_time_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """
    t: [B] (long)
    return: [B, dim]
    """
    device = t.device
    half = dim // 2
    # [half]
    freqs = torch.exp(
        -math.log(10000) * torch.arange(0, half, dtype=torch.float32, device=device) / half
    )
    # [B, 1] * [1, half] -> [B, half]
    args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=1)  # [B, 2*half]
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb  # [B, dim]


#  Cosine beta schedule (DDPM)
def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    """
    Cosine schedule from "Improved Denoising Diffusion Probabilistic Models"
    return: betas: [T]
    """
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float32)
    alphas_cumprod = torch.cos((x / timesteps + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 1e-4, 0.999)


#  ResBlock with time FiLM
class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_emb_dim, groups=8):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.gn1 = nn.GroupNorm(groups, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.gn2 = nn.GroupNorm(groups, out_channels)
        self.act = nn.SiLU()

        # time_emb -> scale & shift
        self.time_proj = nn.Linear(time_emb_dim, out_channels * 2)

        if in_channels != out_channels:
            self.skip = nn.Conv2d(in_channels, out_channels, 1)
        else:
            self.skip = nn.Identity()

    def forward(self, x, t_emb):
        """
        x: [B, C, H, W]
        t_emb: [B, time_emb_dim]
        """
        h = self.conv1(x)
        h = self.gn1(h)

        # FiLM：scale & shift
        temb = self.time_proj(t_emb).unsqueeze(-1).unsqueeze(-1)  # [B, 2C, 1, 1]
        scale, shift = temb.chunk(2, dim=1)
        h = h * (1 + scale) + shift
        h = self.act(h)

        h = self.conv2(h)
        h = self.gn2(h)
        h = self.act(h)

        return h + self.skip(x)


#  UNet for 28x28 MNIST
class UNet(nn.Module):
    def __init__(self, in_channels=1, base_channels=64, time_emb_dim=128):
        super().__init__()
        self.time_emb_dim = time_emb_dim

        self.time_mlp = nn.Sequential(
            nn.Linear(time_emb_dim, time_emb_dim * 4),
            nn.SiLU(),
            nn.Linear(time_emb_dim * 4, time_emb_dim * 4),
            nn.SiLU(),
        )

        c = base_channels

        # Encoder
        self.conv_in = nn.Conv2d(in_channels, c, 3, padding=1)

        self.down1 = ResBlock(c, c, time_emb_dim * 4)  # 28x28
        self.downsample1 = nn.Conv2d(c, c * 2, 4, stride=2, padding=1)  # 28 -> 14

        self.down2 = ResBlock(c * 2, c * 2, time_emb_dim * 4)  # 14x14
        self.downsample2 = nn.Conv2d(c * 2, c * 4, 4, stride=2, padding=1)  # 14 -> 7

        self.bottleneck = ResBlock(c * 4, c * 4, time_emb_dim * 4)  # 7x7

        # Decoder
        self.upsample2 = nn.ConvTranspose2d(c * 4, c * 2, 4, stride=2, padding=1)  # 7 -> 14
        self.up2 = ResBlock(c * 4, c * 2, time_emb_dim * 4)  # concat skip

        self.upsample1 = nn.ConvTranspose2d(c * 2, c, 4, stride=2, padding=1)  # 14 -> 28
        self.up1 = ResBlock(c * 2, c, time_emb_dim * 4)

        self.conv_out = nn.Conv2d(c, in_channels, 1)

    def forward(self, x, t):
        """
        x: [B, 1, 28, 28]
        t: [B] (long)
        """
        t_emb = sinusoidal_time_embedding(t, self.time_emb_dim)  # [B, time_dim]
        t_emb = self.time_mlp(t_emb)  # [B, time_dim*4]

        # Encoder
        x0 = self.conv_in(x)  # [B, c, 28, 28]

        x1 = self.down1(x0, t_emb)  # [B, c, 28, 28]
        x2 = self.downsample1(x1)   # [B, 2c, 14, 14]

        x2 = self.down2(x2, t_emb)  # [B, 2c, 14, 14]
        x3 = self.downsample2(x2)   # [B, 4c, 7, 7]

        x3 = self.bottleneck(x3, t_emb)  # [B, 4c, 7, 7]

        # Decoder
        u2 = self.upsample2(x3)          # [B, 2c, 14, 14]
        u2 = torch.cat([u2, x2], dim=1)  # [B, 4c, 14, 14]
        u2 = self.up2(u2, t_emb)         # [B, 2c, 14, 14]

        u1 = self.upsample1(u2)          # [B, c, 28, 28]
        u1 = torch.cat([u1, x1], dim=1)  # [B, 2c, 28, 28]
        u1 = self.up1(u1, t_emb)         # [B, c, 28, 28]

        out = self.conv_out(u1)          # [B, 1, 28, 28]
        return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=1536)
    parser.add_argument("--sample_batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=5e-4, help="learning rate")
    parser.add_argument("-T", type=int, default=500, help="time steps")
    parser.add_argument("--data_dir", type=str, default="mnist")
    parser.add_argument("--n_samples", type=int, default=10000)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"results_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    
    imgs = sorted([img for img in os.listdir(args.data_dir) if img.endswith(".png")])
    processed_imgs = []

    for img_name in tqdm(imgs, desc="preprocessing"):
        path = os.path.join(args.data_dir, img_name)
        img = Image.open(path).convert("L")
        img = np.array(img, dtype=np.float32) / 255.0  # [0,1]
        img = img * 2.0 - 1.0  # [-1,1]
        img = torch.from_numpy(img).unsqueeze(0)  # [1,28,28]
        processed_imgs.append(img)

    processed_imgs = torch.stack(processed_imgs)  # [N,1,28,28]

    dataset = TensorDataset(processed_imgs)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
    )

    
    #  DDPM 參數
    T = args.T
    betas = cosine_beta_schedule(T).to(device)              # [T]
    alphas = 1.0 - betas                                    # [T]
    alpha_bars = torch.cumprod(alphas, dim=0)               # [T]
    alpha_bars_prev = F.pad(alpha_bars[:-1], (1, 0), value=1.0)

    sqrt_alpha_bars = torch.sqrt(alpha_bars)                # [T]
    sqrt_one_minus_alpha_bars = torch.sqrt(1.0 - alpha_bars)
    sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
    posterior_variance = betas * (1.0 - alpha_bars_prev) / (1.0 - alpha_bars)

    
    def forward_diffusion(x0, t, noise):
        """
        x0: [B,1,28,28], t:[B], noise:[B,1,28,28]
        return x_t
        """
        sqrt_alpha_bar_t = sqrt_alpha_bars[t].view(-1, 1, 1, 1).to(device)
        sqrt_one_minus_alpha_bar_t = sqrt_one_minus_alpha_bars[t].view(-1, 1, 1, 1).to(device)
        return sqrt_alpha_bar_t * x0 + sqrt_one_minus_alpha_bar_t * noise

   
    @torch.no_grad()
    def reverse_diffusion(model, batch_size, num_steps=None):
        model.eval()
        x = torch.randn(batch_size, 1, 28, 28, device=device)

        if (num_steps is None) or (num_steps >= T):
            steps = list(reversed(range(T)))
        else:
            steps = np.linspace(T - 1, 0, num_steps, dtype=int).tolist()

        for t_idx in tqdm(steps, desc="Gen", leave=False):
            t_batch = torch.full((batch_size,), t_idx, device=device, dtype=torch.long)
            noise_pred = model(x, t_batch)

            beta_t = betas[t_idx]
            sqrt_recip_alpha_t = sqrt_recip_alphas[t_idx]
            sqrt_one_minus_alpha_bar_t = sqrt_one_minus_alpha_bars[t_idx]

            # 反推 x0
            mean = sqrt_recip_alpha_t * (x - beta_t / sqrt_one_minus_alpha_bar_t * noise_pred)

            if t_idx > 0:
                noise = torch.randn_like(x)
                sigma_t = torch.sqrt(posterior_variance[t_idx])
                x = mean + sigma_t * noise
            else:
                x = mean

        return x

   
    model = UNet(in_channels=1, base_channels=64, time_emb_dim=128).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    
    # TRAIN
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        num_batches = 0

        pbar = tqdm(dataloader, desc=f"Epoch {epoch}/{args.epochs}")
        for (x0,) in pbar:
            x0 = x0.to(device)  # [B,1,28,28]
            B = x0.size(0)

            t = torch.randint(0, T, (B,), device=device, dtype=torch.long)
            noise = torch.randn_like(x0)

            x_t = forward_diffusion(x0, t, noise)
            noise_pred = model(x_t, t)

            loss = F.mse_loss(noise_pred, noise)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            num_batches += 1
            pbar.set_postfix({
                "loss": f"{loss.item():g}",
                "lr": f"{optimizer.param_groups[0]['lr']:g}"
            })

        scheduler.step()
        avg_loss = epoch_loss / max(1, num_batches)
        print(f"Epoch {epoch}/{args.epochs} - Loss: {avg_loss:g}")


    @torch.no_grad()
    def visualize_denoising_process_8x8(
        model, T,
        betas, sqrt_recip_alphas, sqrt_one_minus_alpha_bars, posterior_variance,
        num_samples=8,
        num_stages=8,
        save_path="diffusion_process.png"
    ):
        import matplotlib.pyplot as plt
        
        device = next(model.parameters()).device
        model.eval()
        
        if num_stages > 1:
            step_interval = T // (num_stages - 1)
            timesteps_to_record = [T - 1 - i * step_interval for i in range(num_stages - 1)] + [0]
        else:
            timesteps_to_record = [0]

        all_samples_stages = []  # [num_samples, num_stages, 1, 28, 28]
        
        for sample_idx in range(num_samples):
            x = torch.randn(1, 1, 28, 28, device=device)
            sample_stages = []
            
            for t_idx in tqdm(reversed(range(T)), 
                            desc=f'Sample {sample_idx+1}/{num_samples}', 
                            leave=False):
                
                if t_idx in timesteps_to_record:
                    sample_stages.append(x.cpu().clone())
                
                t_batch = torch.full((1,), t_idx, device=device, dtype=torch.long)
                noise_pred = model(x, t_batch)
                
                beta_t = betas[t_idx]
                sqrt_recip_alpha_t = sqrt_recip_alphas[t_idx]
                sqrt_one_minus_alpha_bar_t = sqrt_one_minus_alpha_bars[t_idx]
                
                mean = sqrt_recip_alpha_t * (x - beta_t / sqrt_one_minus_alpha_bar_t * noise_pred)
                
                if t_idx > 0:
                    noise = torch.randn_like(x)
                    sigma_t = torch.sqrt(posterior_variance[t_idx])
                    x = mean + sigma_t * noise
                else:
                    x = mean
            
            all_samples_stages.append(torch.cat(sample_stages, dim=0))
        
        all_samples_stages = torch.stack(all_samples_stages, dim=0)
        
        all_samples_stages = (all_samples_stages.clamp(-1, 1) + 1) / 2.0
        
        fig, axes = plt.subplots(num_stages, num_samples, 
                                figsize=(num_samples * 1.5, num_stages * 1.5))
        
        for row in range(num_stages):
            for col in range(num_samples):
                img = all_samples_stages[col, row, 0].numpy()  # [28, 28]
                axes[row, col].imshow(img, cmap='gray', vmin=0, vmax=1)
                axes[row, col].axis('off')
        
        for col in range(num_samples):
            axes[0, col].set_title(f'Sample {col+1}', fontsize=9, pad=5)
        
        for row in range(num_stages):
            t_value = timesteps_to_record[row]
            axes[row, 0].text(-0.15, 0.5, f't={t_value}', 
                            transform=axes[row, 0].transAxes,
                            fontsize=9, va='center', ha='right')
        
        plt.suptitle('Diffusion Process (Top to Bottom: Noise → Clear)', 
                    fontsize=12, y=0.99)
        plt.tight_layout(rect=[0.02, 0, 1, 0.98])
        plt.savefig(save_path, dpi=150, bbox_inches='tight', pad_inches=0.1)
        plt.close()
        
        print(f"Denoising process example saved to: {save_path}\n")
    
    # visualize denoising process
    print("\n" + "="*50)
    visualize_denoising_process_8x8(
        model, T,
        betas, sqrt_recip_alphas, sqrt_one_minus_alpha_bars, posterior_variance,
        num_samples=8,
        num_stages=8,
        save_path="diffusion_process.png"
    )
    print("="*50 + "\n")

    
    # generate samples
    model.eval()

    n_samples = args.n_samples
    total = n_samples
    num_batches = (total + args.sample_batch_size - 1) // args.sample_batch_size
    img_id = 1

    with torch.no_grad():
        for batch_idx in range(num_batches):
            current_batch = min(args.sample_batch_size, total - batch_idx * args.sample_batch_size)
            print(f"Batch {batch_idx + 1}/{num_batches} (size: {current_batch})...")

            samples = reverse_diffusion(model, current_batch, num_steps=T)
            samples = (samples.clamp(-1, 1) + 1) / 2.0  # [0,1]

            for i in range(current_batch):
                img = samples[i, 0].cpu().numpy()
                img = (img * 255).astype(np.uint8)
                Image.fromarray(img, mode="L").save(
                    os.path.join(output_dir, f"{img_id:05d}.png")
                )
                img_id += 1

    print(f"Generation done. Images saved to: {output_dir}")


if __name__ == "__main__":
    main()