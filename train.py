import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torchaudio")
warnings.filterwarnings("ignore", message=".*load_with_torchcodec.*")

import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, roc_auc_score
import matplotlib.pyplot as plt
from dataset import DAICDepressionDataset, PatientBagDataset


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class GradientReversalFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None


class GenderGRL(nn.Module):
    """2-class adversarial gender discriminator active from Batch 1."""
    def __init__(self, in_dim=64, alpha=0.40):
        super().__init__()
        self.alpha = alpha
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(32, 2),
        )

    def forward(self, z, genders):
        valid_mask = torch.tensor(
            [str(g).upper() in ("M", "F") for g in genders],
            device=z.device,
            dtype=torch.bool,
        )
        if not valid_mask.any():
            return torch.tensor(0.0, device=z.device)

        gender_targets = torch.tensor(
            [1 if str(g).upper() == "M" else 0 for g in genders],
            device=z.device,
            dtype=torch.long,
        )
        z_rev = GradientReversalFunction.apply(z[valid_mask], self.alpha)
        logits = self.net(z_rev)
        return F.cross_entropy(logits, gender_targets[valid_mask])


def conditional_gender_alignment_loss(patient_emb, labels, genders):
    """
    Aligns Normal Males with Normal Females AND Depressed Males with Depressed Females
    on the unit sphere so neither gender gets a systematic logit offset.
    """
    z = F.normalize(patient_emb, dim=-1)
    m_mask = torch.tensor([str(g).upper() == "M" for g in genders], device=z.device, dtype=torch.bool)
    f_mask = torch.tensor([str(g).upper() == "F" for g in genders], device=z.device, dtype=torch.bool)

    loss = torch.tensor(0.0, device=z.device)
    active = 0
    for c in (0, 1):
        cm = (labels == c) & m_mask
        cf = (labels == c) & f_mask
        if cm.any() and cf.any():
            mu_m = F.normalize(z[cm].mean(dim=0, keepdim=True), dim=-1)
            mu_f = F.normalize(z[cf].mean(dim=0, keepdim=True), dim=-1)
            loss = loss + (1.0 - (mu_m * mu_f).sum())
            active += 1

    return loss / max(active, 1)


class CosineClassifier(nn.Module):
    """Bounded unit-sphere classifier preventing logit drift across unseen speakers/languages."""
    def __init__(self, in_dim=64, num_classes=2, scale=8.0):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_classes, in_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale

    def forward(self, x):
        x_norm = F.normalize(x, dim=-1)
        w_norm = F.normalize(self.weight, dim=-1)
        return self.scale * F.linear(x_norm, w_norm)


class DilatedTemporalBlock(nn.Module):
    def __init__(self, channels=32, dilation=1, dropout=0.30):
        super().__init__()
        self.conv = nn.Conv1d(
            channels, channels, kernel_size=3, padding=dilation, dilation=dilation, bias=False
        )
        self.bn = nn.BatchNorm1d(channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.drop(self.act(self.bn(self.conv(x))))


class AttentiveStatsPooling(nn.Module):
    def __init__(self, in_dim=32, bottleneck=16):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv1d(in_dim, bottleneck, kernel_size=1),
            nn.Tanh(),
            nn.Conv1d(bottleneck, in_dim, kernel_size=1),
        )

    def forward(self, x):
        weights = F.softmax(self.attn(x), dim=-1)
        mean = torch.sum(x * weights, dim=-1)
        var = torch.sum(((x - mean.unsqueeze(-1)) ** 2) * weights, dim=-1).clamp(min=1e-6)
        std = torch.sqrt(var)
        return torch.cat([mean, std], dim=-1)


class GatedMILAttention(nn.Module):
    """Gated Attention Multiple-Instance Pooling across interview speech segments."""
    def __init__(self, in_dim=64, hidden_dim=32):
        super().__init__()
        self.attn_v = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.Tanh())
        self.attn_u = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.Sigmoid())
        self.attn_w = nn.Linear(hidden_dim, 1)

    def forward(self, bag_feats):
        scores = self.attn_w(self.attn_v(bag_feats) * self.attn_u(bag_feats))
        weights = F.softmax(scores/0.5, dim=1)
        patient_emb = torch.sum(bag_feats * weights, dim=1)
        return patient_emb, weights.squeeze(-1)


class LanguageAgnosticAcousticNet(nn.Module):
    """
    Prosody-Anchored Dual-Stream Language-Agnostic & Speaker-Disentangled Encoder.
    Bottlenecks 2D spectral filters (16-d) so the model relies primarily on
    speaker-normalized paralinguistic & prosodic biomarkers (48-d + 64-d session).
    """
    def __init__(self, num_classes=2, prosody_dim=30, dropout_rate=0.35):
        super().__init__()
        self.spectral_stem = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=(5, 3), stride=(2, 1), padding=(2, 1), bias=False),
            nn.BatchNorm2d(12),
            nn.GELU(),
            nn.Dropout2d(0.30),
            nn.Conv2d(12, 24, kernel_size=(5, 3), stride=(2, 2), padding=(2, 1), bias=False),
            nn.BatchNorm2d(24),
            nn.GELU(),
            nn.Dropout2d(0.30),
            nn.Conv2d(24, 32, kernel_size=(4, 3), stride=(4, 2), padding=(0, 1), bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=(4, 1), stride=(1, 1), padding=(0, 0), bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
        )

        self.temporal_blocks = nn.Sequential(
            DilatedTemporalBlock(32, dilation=1, dropout=0.30),
            DilatedTemporalBlock(32, dilation=2, dropout=0.30),
        )

        self.stats_pool = AttentiveStatsPooling(in_dim=32, bottleneck=16)
        self.spectral_proj = nn.Sequential(
            nn.Linear(64, 16),
            nn.LayerNorm(16),
            nn.GELU(),
        )

        self.prosody_net = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(prosody_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(64, 48),
            nn.LayerNorm(48),
            nn.GELU(),
        )

        # 120 -> 64 session prosody summary: [mean(30), std(30), IQR(30), half_session_drift(30)]
        self.session_prosody_net = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(prosody_dim * 4, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )

        self.fusion = nn.Sequential(
            nn.Linear(16 + 48, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )

        self.mil_pool = GatedMILAttention(in_dim=64, hidden_dim=32)
        self.patient_fusion = nn.Sequential(
            nn.Linear(64 + 64, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.dropout = nn.Dropout(p=dropout_rate)
        self.fc = CosineClassifier(in_dim=64, num_classes=num_classes, scale=10.0)

    def forward_features(self, spec, prosody):
        h = self.spectral_stem(spec).squeeze(2)
        h = self.temporal_blocks(h)
        spec_emb = self.spectral_proj(self.stats_pool(h))
        pros_emb = self.prosody_net(prosody)
        return self.fusion(torch.cat([spec_emb, pros_emb], dim=-1))

    def forward(self, spec, prosody):
        seg_emb = self.forward_features(spec, prosody)
        zeros = torch.zeros_like(prosody)
        pseudo_sess = self.session_prosody_net(torch.cat([prosody, zeros, zeros, zeros], dim=-1))
        pat_emb = self.patient_fusion(torch.cat([seg_emb, pseudo_sess], dim=-1))
        return self.fc(self.dropout(pat_emb))

    def forward_patient_bag(self, spec_bag, prosody_bag):
        P, K = spec_bag.shape[0], spec_bag.shape[1]
        flat_spec = spec_bag.reshape(P * K, *spec_bag.shape[2:])
        flat_pros = prosody_bag.reshape(P * K, *prosody_bag.shape[2:])
        seg_feats = self.forward_features(flat_spec, flat_pros).view(P, K, -1)
        mil_emb, attn_weights = self.mil_pool(seg_feats)

        pros_mean = prosody_bag.mean(dim=1)
        if K > 1:
            pros_std = prosody_bag.std(dim=1, unbiased=False)
            sorted_pros, _ = torch.sort(prosody_bag, dim=1)
            idx_25 = max(0, int(0.25 * (K - 1)))
            idx_75 = min(K - 1, int(0.75 * (K - 1)))
            pros_iqr = sorted_pros[:, idx_75, :] - sorted_pros[:, idx_25, :]
            half = max(1, K // 2)
            pros_drift = prosody_bag[:, half:, :].mean(dim=1) - prosody_bag[:, :half, :].mean(dim=1)
        else:
            pros_std = torch.zeros_like(pros_mean)
            pros_iqr = torch.zeros_like(pros_mean)
            pros_drift = torch.zeros_like(pros_mean)

        sess_stats = torch.cat([pros_mean, pros_std, pros_iqr, pros_drift], dim=-1)
        if self.training:
            sess_stats = sess_stats + 0.06 * torch.randn_like(sess_stats)
        sess_emb = self.session_prosody_net(sess_stats)

        patient_emb = self.patient_fusion(torch.cat([mil_emb, sess_emb], dim=-1))
        logits = self.fc(self.dropout(patient_emb))
        return logits, patient_emb, attn_weights


def compute_prosody_stats(train_seg_ds):
    """Computes feature-wise mean & std on training patients only (zero data leakage)."""
    all_pros = []
    for pid in sorted(train_seg_ds.df["participant_id"].unique()):
        _, pros_bag, _, _, _, _ = train_seg_ds.get_patient_bag(int(pid), max_segments=None)
        all_pros.append(pros_bag)
    stacked = torch.cat(all_pros, dim=0)
    mean = stacked.mean(dim=0)
    std = stacked.std(dim=0).clamp(min=1e-4)
    return mean, std


def find_best_val_threshold(targets, probs):
    best_tau = 0.50
    best_score = -1.0
    for tau in np.linspace(0.45, 0.55, 11):
        preds = [1 if p >= tau else 0 for p in probs]
        f1 = f1_score(targets, preds, average="macro")
        score = f1 - 0.25 * abs(tau - 0.50)
        if score > best_score:
            best_score = score
            best_tau = float(tau)
    final_f1 = f1_score(targets, [1 if p >= best_tau else 0 for p in probs], average="macro")
    return best_tau, final_f1


def train_model():
    set_seed(42)
    os.makedirs("output", exist_ok=True)

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}")

    train_seg_ds = DAICDepressionDataset(split="train")
    val_seg_ds = DAICDepressionDataset(split="val", speaker_to_idx=train_seg_ds.speaker_to_idx)

    pros_mean, pros_std = compute_prosody_stats(train_seg_ds)
    pros_mean_dev = pros_mean.to(device)
    pros_std_dev = pros_std.to(device)

    train_bag_ds = PatientBagDataset(train_seg_ds, bag_size=25)
    val_bag_ds = PatientBagDataset(val_seg_ds, bag_size=25)

    train_loader = DataLoader(train_bag_ds, batch_size=12, shuffle=True, drop_last=True, num_workers=0)
    val_loader = DataLoader(val_bag_ds, batch_size=1, shuffle=False, num_workers=0)

    model = LanguageAgnosticAcousticNet(num_classes=2, prosody_dim=30, dropout_rate=0.35).to(device)
    gender_grl = GenderGRL(in_dim=64, alpha=0.40).to(device)

    class_weights = torch.tensor([1.0, 2.25]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.04)

    epochs = 25
    lambda_prosody = 0.15
    lambda_gender = 0.25
    lambda_g_align = 0.20

    param_groups = [
        {"params": model.parameters(), "lr": 3.5e-4, "weight_decay": 4e-2},
        {"params": gender_grl.parameters(), "lr": 8e-4, "weight_decay": 2e-2},
    ]

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(param_groups)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-5)

    best_val_score = -999.0
    train_losses, val_losses, prosody_losses, adv_losses = [], [], [], []

    print("=================================================================")
    print("Training Prosody-Anchored Language-Agnostic Attention MIL Model")
    print(f"Trainable Backbone Parameters: {trainable_params:,}")
    print(f"Train Patients: {len(train_bag_ds)} | Epochs: {epochs} | Class Weights: [1.0, 2.25]")
    print("=================================================================\n")

    for epoch in range(epochs):
        model.train()
        gender_grl.train()

        running_total_loss = 0.0
        running_prosody_loss = 0.0
        running_adv_loss = 0.0
        n_samples = 0

        for spec_bag, pros_bag, labels, _, genders, _ in train_loader:
            spec_bag = spec_bag.to(device)
            pros_bag = ((pros_bag.to(device) - pros_mean_dev) / pros_std_dev).clamp(-4.0, 4.0)
            labels = labels.to(device)

            spec_bwd_bag = torch.flip(spec_bag, dims=[-1]).clone()
            spec_bwd_bag[:, :, 1, :, :] = -spec_bwd_bag[:, :, 1, :, :]

            optimizer.zero_grad()

            logits_fwd, emb_fwd, _ = model.forward_patient_bag(spec_bag, pros_bag)
            _, emb_bwd, _ = model.forward_patient_bag(spec_bwd_bag, pros_bag)

            loss_cls = criterion(logits_fwd, labels)
            loss_prosody = (1.0 - F.cosine_similarity(emb_fwd, emb_bwd, dim=-1)).mean()
            loss_gen = gender_grl(emb_fwd, genders)
            loss_g_align = conditional_gender_alignment_loss(emb_fwd, labels, genders)

            total_loss = (
                loss_cls
                + (lambda_prosody * loss_prosody)
                + (lambda_gender * loss_gen)
                + (lambda_g_align * loss_g_align)
            )

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
            optimizer.step()

            batch_sz = spec_bag.size(0)
            n_samples += batch_sz
            running_total_loss += total_loss.item() * batch_sz
            running_prosody_loss += loss_prosody.item() * batch_sz
            running_adv_loss += (loss_gen.item() + loss_g_align.item()) * batch_sz

        scheduler.step()
        epoch_train_loss = running_total_loss / max(n_samples, 1)
        epoch_prosody_loss = running_prosody_loss / max(n_samples, 1)
        epoch_adv_loss = running_adv_loss / max(n_samples, 1)

        train_losses.append(epoch_train_loss)
        prosody_losses.append(epoch_prosody_loss)
        adv_losses.append(epoch_adv_loss)

        model.eval()
        val_loss = 0.0
        val_subj_probs, val_subj_targets = [], []

        with torch.no_grad():
            for spec_bag, pros_bag, labels, _, _, _ in val_loader:
                spec_bag = spec_bag.to(device)
                pros_bag = ((pros_bag.to(device) - pros_mean_dev) / pros_std_dev).clamp(-4.0, 4.0)
                labels = labels.to(device)

                logits, _, _ = model.forward_patient_bag(spec_bag, pros_bag)
                loss = criterion(logits, labels)
                val_loss += loss.item()

                probs = torch.softmax(logits, dim=-1)[0]
                dep_p = float(probs[1].item())
                val_subj_probs.append(dep_p)
                val_subj_targets.append(int(labels.item()))

        epoch_val_loss = val_loss / len(val_loader)
        val_losses.append(epoch_val_loss)

        best_tau, val_f1 = find_best_val_threshold(val_subj_targets, val_subj_probs)
        val_auc = roc_auc_score(val_subj_targets, val_subj_probs)
        val_combo = 0.75 * val_auc + 0.25 * val_f1 - 0.25 * epoch_val_loss

        print(
            f"Epoch {epoch+1:02d}/{epochs} | Train Loss: {epoch_train_loss:.4f} | "
            f"Prosody: {epoch_prosody_loss:.4f} | Val Loss: {epoch_val_loss:.4f} | "
            f"Val Macro-F1: {val_f1:.4f} (tau={best_tau:.2f}) | Val AUROC: {val_auc:.4f}"
        )

        if val_combo >= best_val_score and epoch >= 6:
            best_val_score = val_combo
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "best_threshold": best_tau,
                    "prosody_mean": pros_mean.cpu(),
                    "prosody_std": pros_std.cpu(),
                },
                "output/best_model.pth",
            )
            print(
                f"  --> Saved best checkpoint (Val Macro-F1: {val_f1:.4f} | Val AUROC: {val_auc:.4f} | tau={best_tau:.2f})!"
            )

    plt.figure(figsize=(14, 4.5))
    plt.subplot(1, 3, 1)
    plt.plot(range(1, epochs + 1), train_losses, label="Train Total Loss")
    plt.plot(range(1, epochs + 1), val_losses, label="Val Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Patient-Level Classification Loss")
    plt.legend()

    plt.subplot(1, 3, 2)
    plt.plot(range(1, epochs + 1), prosody_losses, label="Lexical-Order Destruction Loss", color="purple")
    plt.xlabel("Epochs")
    plt.ylabel("1 - Cosine Similarity")
    plt.title("Language-Agnostic Prosody")
    plt.legend()

    plt.subplot(1, 3, 3)
    plt.plot(range(1, epochs + 1), adv_losses, label="Gender Disentanglement", color="teal")
    plt.xlabel("Epochs")
    plt.ylabel("Loss")
    plt.title("Gender Disentanglement")
    plt.legend()

    plt.tight_layout()
    plt.savefig("output/loss_curve.png")
    print("\nLoss curves saved to output/loss_curve.png")


if __name__ == "__main__":
    train_model()
