import torch
import math

class DiffusionScheduler3D:
    def __init__(self, num_timesteps=6, beta_schedule="cosine", beta_start=0.0001, beta_end=0.02):
        self.num_timesteps = num_timesteps
        self.beta_schedule = beta_schedule
        
        if beta_schedule == "linear":
            betas = torch.linspace(beta_start, beta_end, num_timesteps, dtype=torch.float32)
        elif beta_schedule == "cosine":
            betas = self._cosine_beta_schedule(num_timesteps)
        else:
            raise NotImplementedError(f"{beta_schedule} is not implemented")
            
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

    def _cosine_beta_schedule(self, timesteps, s=0.008):
        steps = timesteps + 1
        x = torch.linspace(0, timesteps, steps)
        alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clip(betas, 0.0001, 0.9999)

    def register_buffer(self, name, val):
        setattr(self, name, val)

    def add_noise(self, original_boxes, noise, timesteps):
        """
        Add noise to 3D bounding boxes.
        original_boxes: [B, N, 7] or [B, N, 10]
        """
        sqrt_alpha_prod = self.sqrt_alphas_cumprod[timesteps].view(-1, 1, 1)
        sqrt_one_minus_alpha_prod = self.sqrt_one_minus_alphas_cumprod[timesteps].view(-1, 1, 1)
        
        noisy_boxes = sqrt_alpha_prod * original_boxes + sqrt_one_minus_alpha_prod * noise
        return noisy_boxes
