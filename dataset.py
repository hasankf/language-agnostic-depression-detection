import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torchaudio")
warnings.filterwarnings("ignore", message=".*load_with_torchcodec.*")

import os
import glob
import random
import pandas as pd
import torch
import torchaudio
import torchaudio.transforms as T
from torch.utils.data import Dataset, DataLoader


class DAICDepressionDataset(Dataset):
    def __init__(
        self,
        metadata_path="data_daic/metadata.csv",
        split="train",
        sample_rate=16000,
        duration=3,
        speaker_to_idx=None,
    ):
        self.sample_rate = sample_rate
        self.target_length = int(sample_rate * duration)
        self.split = split

        if not os.path.exists(metadata_path) and os.path.exists("metadata.csv"):
            metadata_path = "metadata.csv"

        df = pd.read_csv(metadata_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.classes = ["Normal", "Depressed"]

        self.df["within_pid_idx"] = self.df.groupby("participant_id").cumcount()
        self.pid_counts = self.df.groupby("participant_id").size().to_dict()

        if speaker_to_idx is not None:
            self.speaker_to_idx = speaker_to_idx
        elif split == "train":
            unique_pids = sorted(self.df["participant_id"].unique())
            self.speaker_to_idx = {int(pid): idx for idx, pid in enumerate(unique_pids)}
        else:
            self.speaker_to_idx = {}

        self.num_speakers = len(self.speaker_to_idx)

        self.mel_spectrogram = T.MelSpectrogram(
            sample_rate=self.sample_rate,
            n_fft=1024,
            hop_length=320,
            n_mels=64,
        )
        self.mfcc_transform = T.MFCC(
            sample_rate=self.sample_rate,
            n_mfcc=13,
            melkwargs={"n_fft": 1024, "hop_length": 320, "n_mels": 64},
        )
        self.amp_to_db = T.AmplitudeToDB()
        self.freq_mask = T.FrequencyMasking(freq_mask_param=10)
        self.time_mask = T.TimeMasking(time_mask_param=20)

        self.pid_data_cache = {}
        self.transcript_filtered_pids = set()

    def __len__(self):
        return len(self.df)

    def _compute_session_baselines(self, usable_wav):
        """Per-speaker median F0, active loudness, spectral tilt, and ZCR to erase gender/mic bias."""
        max_len = min(usable_wav.shape[1], self.sample_rate * 120)
        ref_wav = usable_wav[:, :max_len]
        if ref_wav.shape[1] < self.target_length:
            ref_wav = torch.nn.functional.pad(ref_wav, (0, self.target_length - ref_wav.shape[1]))

        try:
            f0 = torchaudio.functional.detect_pitch_frequency(ref_wav, self.sample_rate).squeeze(0)
            voiced = f0[(f0 > 55.0) & (f0 < 400.0)]
            f0_med = float(torch.median(voiced).item()) if voiced.numel() > 10 else 150.0
        except Exception:
            f0_med = 150.0

        mel = self.mel_spectrogram(ref_wav).squeeze(0)
        mel_db = self.amp_to_db(mel)
        frame_energy = mel_db.mean(dim=0)
        active_mask = frame_energy > torch.quantile(frame_energy, 0.25)
        rms_med = (
            float(torch.median(frame_energy[active_mask]).item())
            if active_mask.any()
            else float(torch.median(frame_energy).item())
        )

        tilt = mel_db[:16, :].mean(dim=0) - mel_db[32:, :].mean(dim=0)
        tilt_med = (
            float(torch.median(tilt[active_mask]).item())
            if active_mask.any()
            else float(torch.median(tilt).item())
        )

        wav_1d_ref = ref_wav.squeeze(0)
        if wav_1d_ref.numel() >= 400:
            frames_ref = wav_1d_ref.unfold(0, 400, 320)
            zcr_ref = ((frames_ref[:, 1:] * frames_ref[:, :-1]) < 0).float().mean(dim=1)
            zcr_med = float(torch.median(zcr_ref).item())
        else:
            zcr_med = 0.08

        return f0_med, rms_med, tilt_med, zcr_med

    def _extract_segment_features(self, segment_wav, baselines):
        """Returns (3, 64, 151) dynamic spectrogram and 30-d speaker-normalized prosody vector."""
        if segment_wav.shape[1] < self.target_length:
            pad = self.target_length - segment_wav.shape[1]
            segment_wav = torch.nn.functional.pad(segment_wav, (0, pad))
        else:
            segment_wav = segment_wav[:, :self.target_length]

        f0_med, rms_med, tilt_med, zcr_med = baselines

        # 1. Dynamic Spectrogram Stream: [CMN-Mel, Delta, Delta2]
        spec = self.mel_spectrogram(segment_wav)
        spec_db = self.amp_to_db(spec)
        freq_mean = spec_db.mean(dim=-1, keepdim=True)
        cmn_spec = (spec_db - freq_mean) / 15.0

        delta1 = torchaudio.functional.compute_deltas(cmn_spec)
        delta2 = torchaudio.functional.compute_deltas(delta1)
        feat_3ch = torch.cat([cmn_spec, delta1, delta2], dim=0)

        # 2. Speaker-Normalized Paralinguistic & Voice-Quality Stream (30 features)
        mel_2d = spec_db.squeeze(0)
        cmn_2d = cmn_spec.squeeze(0)
        d1_2d = delta1.squeeze(0)
        d2_2d = delta2.squeeze(0)

        # A. Pitch Prosody in Speaker-Relative Semitones (monotone / blunted affect)
        try:
            f0 = torchaudio.functional.detect_pitch_frequency(segment_wav, self.sample_rate).squeeze(0)
            voiced = f0[(f0 > 55.0) & (f0 < 400.0)]
            voiced_ratio = float(voiced.numel()) / max(float(f0.numel()), 1.0)
            if voiced.numel() > 3:
                f0_st = 12.0 * torch.log2(voiced / max(f0_med, 55.0))
                f0_std = float(f0_st.std().item())
                f0_iqr = float((torch.quantile(f0_st, 0.75) - torch.quantile(f0_st, 0.25)).item())
                f0_rng = float((torch.quantile(f0_st, 0.90) - torch.quantile(f0_st, 0.10)).item())
                f0_diff = torch.abs(f0_st[1:] - f0_st[:-1])
                f0_vel_mean = float(f0_diff.mean().item())
                f0_vel_std = float(f0_diff.std().item()) if f0_diff.numel() > 1 else 0.0
                f0_skew = float(((f0_st - f0_st.mean()) ** 3).mean().item() / (f0_std ** 3 + 1e-4))
            else:
                f0_std = f0_iqr = f0_rng = f0_vel_mean = f0_vel_std = f0_skew = 0.0
        except Exception:
            voiced_ratio = f0_std = f0_iqr = f0_rng = f0_vel_mean = f0_vel_std = f0_skew = 0.0

        # B. Loudness Envelope, Pause Dynamics & Syllable Rhythm (psychomotor slowing)
        frame_db = mel_2d.mean(dim=0) - rms_med
        rms_std = float(frame_db.std().item())
        rms_iqr = float((torch.quantile(frame_db, 0.75) - torch.quantile(frame_db, 0.25)).item())
        rms_vel = torch.abs(frame_db[1:] - frame_db[:-1])
        rms_vel_mean = float(rms_vel.mean().item())
        rms_vel_std = float(rms_vel.std().item())

        is_pause = (frame_db < -12.0).float()
        pause_ratio = float(is_pause.mean().item())
        speech_burst_ratio = 1.0 - pause_ratio
        pause_transitions = float(torch.abs(is_pause[1:] - is_pause[:-1]).mean().item())

        env = frame_db - frame_db.mean()
        fft_mag = torch.abs(torch.fft.rfft(env))
        freqs = torch.fft.rfftfreq(env.numel(), d=0.02)
        tot_energy = fft_mag[(freqs >= 0.5) & (freqs <= 12.0)].sum().item() + 1e-5
        syl_mod_ratio = float(fft_mag[(freqs >= 3.0) & (freqs <= 6.0)].sum().item() / tot_energy)
        phrase_mod_ratio = float(fft_mag[(freqs >= 0.5) & (freqs < 3.0)].sum().item() / tot_energy)

        # C. Articulatory Velocity & Voice Quality (language-agnostic)
        flux = torch.norm(d1_2d, dim=0)
        flux_mean = float(flux.mean().item())
        flux_std = float(flux.std().item())
        accel_mean = float(torch.abs(d2_2d).mean().item())

        tilt = (mel_2d[:16, :].mean(dim=0) - mel_2d[32:, :].mean(dim=0)) - tilt_med
        tilt_mean = float(tilt.mean().item())
        tilt_std = float(tilt.std().item())

        var_low = float(cmn_2d[:16, :].var(dim=-1).mean().item())
        var_mid = float(cmn_2d[16:40, :].var(dim=-1).mean().item())
        var_high = float(cmn_2d[40:, :].var(dim=-1).mean().item())

        prob_spec = torch.softmax(cmn_2d * 5.0, dim=0)
        spec_ent = -(prob_spec * torch.log(prob_spec + 1e-8)).sum(dim=0)
        ent_mean = float(spec_ent.mean().item())
        ent_std = float(spec_ent.std().item())

        mfcc = self.mfcc_transform(segment_wav).squeeze(0)[1:]
        mfcc_d1 = torchaudio.functional.compute_deltas(mfcc)
        mfcc_d2 = torchaudio.functional.compute_deltas(mfcc_d1)
        mfcc_vel_std = float(mfcc_d1.std(dim=-1).mean().item())
        mfcc_acc_std = float(mfcc_d2.std(dim=-1).mean().item())

        wav_1d = segment_wav.squeeze(0)
        frames = wav_1d.unfold(0, 400, 320)
        zcr = ((frames[:, 1:] * frames[:, :-1]) < 0).float().mean(dim=1)
        zcr_rel_mean = float((zcr - zcr_med).mean().item()) / max(zcr_med, 0.02)
        zcr_rel_std = float(zcr.std().item()) / max(zcr_med, 0.02)

        prosody_vec = torch.tensor(
            [
                f0_std / 3.0,
                f0_iqr / 4.0,
                f0_rng / 6.0,
                f0_vel_mean / 1.5,
                f0_vel_std / 1.5,
                f0_skew / 2.0,
                voiced_ratio,
                rms_std / 10.0,
                rms_iqr / 15.0,
                rms_vel_mean / 3.0,
                rms_vel_std / 3.0,
                pause_ratio,
                speech_burst_ratio,
                pause_transitions * 5.0,
                syl_mod_ratio,
                phrase_mod_ratio,
                flux_mean / 2.0,
                flux_std / 1.0,
                accel_mean / 0.2,
                tilt_mean / 10.0,
                tilt_std / 5.0,
                var_low,
                var_mid,
                var_high,
                ent_mean / 4.0,
                ent_std / 0.5,
                mfcc_vel_std / 10.0,
                mfcc_acc_std / 5.0,
                zcr_rel_mean,
                zcr_rel_std,
            ],
            dtype=torch.float32,
        )
        prosody_vec = torch.nan_to_num(prosody_vec, nan=0.0, posinf=0.0, neginf=0.0).clamp(-5.0, 5.0)
        return feat_3ch.detach(), prosody_vec.detach()

    def _load_audio_file(self, wav_path):
        waveform, sr = torchaudio.load(wav_path)
        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, self.sample_rate)
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
        return waveform

    def _extract_participant_only_audio(self, full_wav, session_dir, pid):
        """Strips interviewer (Ellie) turns using DAIC-WOZ *_TRANSCRIPT.csv."""
        csv_files = glob.glob(os.path.join(session_dir, "*.csv"))
        transcript_files = [f for f in csv_files if "transcript" in os.path.basename(f).lower()]
        if not transcript_files:
            return full_wav

        try:
            tdf = pd.read_csv(transcript_files[0], sep=None, engine="python")
            tdf.columns = [str(c).strip().lower() for c in tdf.columns]
            if not {"start_time", "stop_time", "speaker"}.issubset(set(tdf.columns)):
                return full_wav

            part_df = tdf[tdf["speaker"].astype(str).str.strip().str.lower() == "participant"].copy()
            part_df["start_time"] = pd.to_numeric(part_df["start_time"], errors="coerce")
            part_df["stop_time"] = pd.to_numeric(part_df["stop_time"], errors="coerce")
            part_df = part_df.dropna(subset=["start_time", "stop_time"])

            chunks = []
            max_samples = full_wav.shape[1]
            for _, trow in part_df.iterrows():
                s_idx = max(0, int(float(trow["start_time"]) * self.sample_rate))
                e_idx = min(max_samples, int(float(trow["stop_time"]) * self.sample_rate))
                if e_idx - s_idx >= int(0.5 * self.sample_rate):
                    chunks.append(full_wav[:, s_idx:e_idx])

            if chunks:
                concat_wav = torch.cat(chunks, dim=1)
                if concat_wav.shape[1] >= self.target_length * 5:
                    self.transcript_filtered_pids.add(pid)
                    return concat_wav
        except Exception:
            pass

        return full_wav

    def _prepare_participant_data(self, pid, session_dir):
        if pid in self.pid_data_cache:
            return

        num_needed = int(self.pid_counts[pid])
        pid_rows = self.df[self.df["participant_id"] == pid]

        explicit_col = next(
            (c for c in ["wav_path", "audio_path", "clip_path", "file_path", "filename"] if c in self.df.columns),
            None,
        )
        with torch.no_grad():
            if explicit_col is not None:
                wavs = []
                for path_val in pid_rows[explicit_col]:
                    full_path = str(path_val) if os.path.exists(str(path_val)) else os.path.join(session_dir, str(path_val))
                    wavs.append(self._load_audio_file(full_path))
                baselines = self._compute_session_baselines(torch.cat(wavs, dim=1))
                self.pid_data_cache[pid] = [self._extract_segment_features(w, baselines) for w in wavs]
                return

            wav_files = sorted(glob.glob(os.path.join(session_dir, "*.wav")))
            if not wav_files:
                raise FileNotFoundError(f"No .wav audio file found inside folder: '{session_dir}'")

            if len(wav_files) >= num_needed:
                wavs = [self._load_audio_file(wav_files[k]) for k in range(num_needed)]
                baselines = self._compute_session_baselines(torch.cat(wavs, dim=1))
                self.pid_data_cache[pid] = [self._extract_segment_features(w, baselines) for w in wavs]
                return

            full_wav = self._load_audio_file(wav_files[0])
            usable_wav = self._extract_participant_only_audio(full_wav, session_dir, pid)

            if pid not in self.transcript_filtered_pids and usable_wav.shape[1] > (num_needed + 3) * self.target_length:
                usable_wav = usable_wav[:, 5 * self.sample_rate :]

            baselines = self._compute_session_baselines(usable_wav)
            n_windows = usable_wav.shape[1] // self.target_length

            if n_windows <= 1:
                item = self._extract_segment_features(usable_wav, baselines)
                self.pid_data_cache[pid] = [(item[0].clone(), item[1].clone()) for _ in range(num_needed)]
                return

            windows = usable_wav[:, : n_windows * self.target_length].view(n_windows, self.target_length)
            rms = torch.sqrt(torch.mean(windows ** 2, dim=1))

            if n_windows > num_needed * 2:
                energy_thresh = torch.quantile(rms, 0.25)
                active_indices = torch.nonzero(rms >= energy_thresh, as_tuple=True)[0]
                if len(active_indices) < num_needed:
                    active_indices = torch.arange(n_windows)
            else:
                active_indices = torch.arange(n_windows)

            pick_positions = torch.linspace(0, len(active_indices) - 1, steps=num_needed).long()
            chosen_windows = active_indices[pick_positions]

            items = []
            for win_idx in chosen_windows:
                seg = windows[win_idx].unsqueeze(0)
                items.append(self._extract_segment_features(seg, baselines))

            self.pid_data_cache[pid] = items

    def get_patient_bag(self, pid, max_segments=None):
        """Returns all cached (or subsampled) segments for a single participant."""
        row = self.df[self.df["participant_id"] == pid].iloc[0]
        label = int(row["label"])
        gender = str(row["gender"]) if "gender" in row else "Unknown"
        session_dir = str(row["session_dir"])
        speaker_idx = self.speaker_to_idx.get(int(pid), -1)

        with torch.no_grad():
            self._prepare_participant_data(int(pid), session_dir)
            items = self.pid_data_cache[int(pid)]

            if max_segments is not None and len(items) > max_segments:
                indices = random.sample(range(len(items)), max_segments)
            else:
                indices = list(range(len(items)))

            specs, prosodies = [], []
            for k in indices:
                sp, pr = items[k]
                sp = sp.clone()
                if self.split == "train":
                    sp = self.freq_mask(sp)
                    sp = self.time_mask(sp)
                specs.append(sp)
                prosodies.append(pr.clone())

        return torch.stack(specs), torch.stack(prosodies), label, int(pid), gender, speaker_idx

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        label = int(row["label"])
        pid = int(row["participant_id"])
        within_idx = int(row["within_pid_idx"])
        gender = str(row["gender"]) if "gender" in row else "Unknown"
        session_dir = str(row["session_dir"])
        speaker_idx = self.speaker_to_idx.get(pid, -1)

        with torch.no_grad():
            self._prepare_participant_data(pid, session_dir)
            spec, prosody = self.pid_data_cache[pid][within_idx]
            spec = spec.clone()
            prosody = prosody.clone()

            if self.split == "train":
                spec = self.freq_mask(spec)
                spec = self.time_mask(spec)

        return spec.detach(), prosody.detach(), label, pid, gender, speaker_idx


class PatientBagDataset(Dataset):
    """Wraps DAICDepressionDataset to yield subject-level segment bags for Attention MIL."""
    def __init__(self, base_dataset, bag_size=12):
        self.base = base_dataset
        self.bag_size = bag_size
        self.pids = sorted(self.base.df["participant_id"].unique().tolist())

    def __len__(self):
        return len(self.pids)

    def __getitem__(self, idx):
        pid = self.pids[idx]
        max_segs = self.bag_size if self.base.split == "train" else None
        return self.base.get_patient_bag(pid, max_segments=max_segs)


def get_daic_dataloaders(metadata_path="data_daic/metadata.csv", batch_size=32):
    train_dataset = DAICDepressionDataset(metadata_path, split="train")
    val_dataset = DAICDepressionDataset(
        metadata_path, split="val", speaker_to_idx=train_dataset.speaker_to_idx
    )
    test_dataset = DAICDepressionDataset(
        metadata_path, split="test", speaker_to_idx=train_dataset.speaker_to_idx
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=0,
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader, train_dataset
