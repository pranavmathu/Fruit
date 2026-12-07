"""
degradation_layer.py
====================
Simulates real smartphone camera degradation DURING TRAINING ONLY.
Calibrated to mid-range Android phone characteristics.
 
Degradations applied:
  1. Motion blur     — hand shake / camera movement
  2. Signal noise    — phone sensor ISO noise (signal-dependent)
  3. JPEG artefacts  — differentiable approximation via downscale-upscale
  4. Resolution loss — low-res camera simulation
 
Severity is controlled per epoch (curriculum in Stage 4).
  severity = 0.0  → no degradation (Stages 1–3)
  severity = 0.2  → mild  (Stage 4 start)
  severity = 1.0  → heavy (Stage 4 end)
 
The layer is a no-op in model.eval() mode, so validation/test
always uses clean images.
"""
 
import torch
import torch.nn as nn
import torch.nn.functional as F
 
 
class DegradationLayer(nn.Module):
 
    def __init__(self, severity: float = 0.0):
        super().__init__()
        self.severity = severity   # float in [0, 1]
 
    # ── Individual degradations ───────────────────────────────────────────────
 
    def apply_motion_blur(self, x: torch.Tensor) -> torch.Tensor:
        """Horizontal motion kernel calibrated to phone shake at ~1/30s shutter."""
        if self.severity < 0.1:
            return x
 
        kernel_size = max(3, int(3 + self.severity * 4))
        if kernel_size % 2 == 0:
            kernel_size += 1
 
        if torch.rand(1).item() > self.severity:
            return x
 
        kernel = torch.zeros(kernel_size, kernel_size, device=x.device)
        kernel[kernel_size // 2, :] = 1.0 / kernel_size
        kernel = kernel.view(1, 1, kernel_size, kernel_size)
        kernel = kernel.expand(3, 1, kernel_size, kernel_size)
        padding = kernel_size // 2
        return F.conv2d(x, kernel, padding=padding, groups=3)
 
    def apply_noise(self, x: torch.Tensor) -> torch.Tensor:
        """Signal-dependent Gaussian noise matching phone ISO 200–1600 range."""
        if self.severity < 0.05:
            return x
        noise_std = 0.01 + self.severity * 0.05
        noise = torch.randn_like(x) * noise_std
        shadow_weight = 1.0 - x.detach().clamp(0, 1) * 0.5
        x = x + noise * shadow_weight
        return x.clamp(0, 1)
 
    def apply_jpeg_compression(self, x: torch.Tensor) -> torch.Tensor:
        """Approximate JPEG block artefacts via down-then-up scaling."""
        if self.severity < 0.1:
            return x
        if torch.rand(1).item() > self.severity * 0.8:
            return x
        h, w   = x.shape[2], x.shape[3]
        scale  = max(0.5, 1.0 - self.severity * 0.3)
        x_small = F.interpolate(x, scale_factor=scale,
                                mode='bilinear', align_corners=False,
                                recompute_scale_factor=True)
        x = F.interpolate(x_small, size=(h, w),
                          mode='bilinear', align_corners=False)
        return x
 
    def apply_downsampling(self, x: torch.Tensor) -> torch.Tensor:
        """Simulate lower effective resolution from budget phone sensors."""
        if self.severity < 0.2:
            return x
        if torch.rand(1).item() > self.severity * 0.6:
            return x
        h, w   = x.shape[2], x.shape[3]
        scale  = max(0.6, 1.0 - self.severity * 0.2)
        x_small = F.interpolate(x, scale_factor=scale,
                                mode='bilinear', align_corners=False,
                                recompute_scale_factor=True)
        x = F.interpolate(x_small, size=(h, w), mode='nearest')
        return x
 
    # ── Public API ────────────────────────────────────────────────────────────
 
    def update_severity(self, severity: float):
        """Call each epoch in Stage 4 to progressively increase degradation."""
        self.severity = float(min(1.0, max(0.0, severity)))
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.severity < 0.05:
            return x
        x = self.apply_motion_blur(x)
        x = self.apply_noise(x)
        x = self.apply_jpeg_compression(x)
        x = self.apply_downsampling(x)
        return x
 
    def __repr__(self):
        return f"DegradationLayer(severity={self.severity:.2f})"
 
 
# ── Quick sanity check ────────────────────────────────────────────────────────
if __name__ == '__main__':
    layer = DegradationLayer(severity=0.8)
    layer.train()
    dummy = torch.rand(1, 3, 224, 224)
    out   = layer(dummy)
    print("Input  shape:", dummy.shape)
    print("Output shape:", out.shape)
    print("Output min/max:", round(out.min().item(), 4), round(out.max().item(), 4))
    print("degradation_layer.py verified OK!")
 