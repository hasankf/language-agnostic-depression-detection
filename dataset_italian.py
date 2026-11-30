import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="torchaudio")
warnings.filterwarnings("ignore", message=".*load_with_torchcodec.*")

import os
import re
import glob
import random
import pandas as pd
import torch
import torchaudio
import torchaudio.transforms as T
from torch.utils.data import Dataset

from dataset import DAICDepressionDataset


def _natural_sort_key(path):
    """Sorts clip_2.wav before clip_10.wav to preserve chronological interview order."""
    parts = re.split(r"(\d+)", os.path.basename(path))
    return [int(p) if p.isdigit() else p.lower() for p in parts]


def _parse_androids_metadata(text):
    """
    Parses Androids-Corpus naming convention: nn_XGmm_t
      - nn : unique integer ID within group (01, 27, ...)
      - X  : condition ('P' = Depressed -> 1, 'C' = Normal -> 0)
      - G  : gender ('M', 'F', or 'X' for undisclosed -> 'Unknown')
    Returns (unique_speaker_id, label, gender) or None if no match.
    """
    match = re.search(r"(?:^|[^0-9A-Za-z])(\d+)_([PC])([MFX])?", text)
    if not match:
        return None

    nn_str, cond_char, gender_char = match.group(1), match.group(2), match.group(3)
    speaker_id = f"{nn_str}_{cond_char}"
    label = 1 if cond_char == "P" else 0

    if gender_char == "M":
        gender = "M"
    elif gender_char == "F":
        gender = "F"
    else:
        gender = "Unknown"

    return speaker_id, label, gender


class ItalianAndroidsDataset(DAICDepressionDataset):
    """
    Zero-shot evaluation dataset for the Italian Androids-Corpus.
    Reuses DAICDepressionDataset's exact 3-channel CMN-Mel spectrogram and
    30-feature speaker-normalized prosody extractors without modification.
    """

    def __init__(
        self,
        corpus_dir="Androids-Corpus",
        task="interview",
        segments_per_patient=25,
        sample_rate=16000,
        duration=3,
    ):
        # Initialize Dataset without loading English DAIC-WOZ metadata.csv
        Dataset.__init__(self)

        self.corpus_dir = corpus_dir
        self.task = task.lower().strip()
        self.segments_per_patient = int(segments_per_patient)
        self.sample_rate = sample_rate
        self.target_length = int(sample_rate * duration)
        self.split = "test"
        self.classes = ["Normal", "Depressed"]

        # Exact same acoustic transforms as DAICDepressionDataset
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

        self.speaker_to_idx = {}
        self.num_speakers = 0
        self.pid_data_cache = {}
        self.speaker_wav_paths = {}

        self._index_corpus()

    def _index_corpus(self):
        if self.task == "interview":
            task_root = os.path.join(self.corpus_dir, "Interview-Task", "audio_clip")
        elif self.task == "reading":
            task_root = os.path.join(self.corpus_dir, "Reading-Task")
        else:
            raise ValueError(f"Unsupported task '{self.task}'. Use 'interview' or 'reading'.")

        if not os.path.isdir(task_root):
            raise FileNotFoundError(
                f"Could not find '{task_root}'. Ensure 'Androids-Corpus' is placed in your project folder."
            )

        wav_paths = glob.glob(os.path.join(task_root, "**", "*.wav"), recursive=True)
        if not wav_paths:
            raise FileNotFoundError(f"No .wav files found inside '{task_root}'.")

        grouped = {}
        for wpath in wav_paths:
            fname = os.path.splitext(os.path.basename(wpath))[0]
            parent_name = os.path.basename(os.path.dirname(wpath))

            parsed = _parse_androids_metadata(fname) or _parse_androids_metadata(parent_name)
            if parsed is None:
                continue

            speaker_id, label, gender = parsed
            if speaker_id not in grouped:
                grouped[speaker_id] = {
                    "participant_id": speaker_id,
                    "label": label,
                    "gender": gender,
                    "session_dir": os.path.dirname(wpath),
                    "wavs": [],
                }
            grouped[speaker_id]["wavs"].append(wpath)

        records = []
        for pid in sorted(grouped.keys()):
            info = grouped[pid]
            sorted_wavs = sorted(info["wavs"], key=_natural_sort_key)
            self.speaker_wav_paths[pid] = sorted_wavs
            for seg_idx in range(self.segments_per_patient):
                records.append(
                    {
                        "participant_id": pid,
                        "label": info["label"],
                        "gender": info["gender"],
                        "session_dir": info["session_dir"],
                        "within_pid_idx": seg_idx,
                    }
                )

        self.df = pd.DataFrame(records)
        self.pid_counts = {pid: self.segments_per_patient for pid in grouped.keys()}

    def _prepare_participant_data(self, pid, session_dir=None):
        if pid in self.pid_data_cache:
            return

        num_needed = self.segments_per_patient
        wav_paths = self.speaker_wav_paths[pid]

        with torch.no_grad():
            wav_chunks = [self._load_audio_file(p) for p in wav_paths]
            usable_wav = torch.cat(wav_chunks, dim=1)

            baselines = self._compute_session_baselines(usable_wav)
            total_samples = usable_wav.shape[1]
            n_windows = total_samples // self.target_length

            if n_windows <= 1:
                item = self._extract_segment_features(usable_wav, baselines)
                self.pid_data_cache[pid] = [
                    (item[0].clone(), item[1].clone()) for _ in range(num_needed)
                ]
                return

            if n_windows >= num_needed:
                windows = usable_wav[:, : n_windows * self.target_length].view(
                    n_windows, self.target_length
                )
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
                items = [
                    self._extract_segment_features(windows[idx].unsqueeze(0), baselines)
                    for idx in chosen_windows
                ]
            else:
                # Smooth overlapping windows when total speaker audio < 75 seconds
                starts = torch.linspace(
                    0, max(0, total_samples - self.target_length), steps=num_needed
                ).long()
                items = [
                    self._extract_segment_features(
                        usable_wav[:, int(s) : int(s) + self.target_length], baselines
                    )
                    for s in starts
                ]

            self.pid_data_cache[pid] = items

    def get_patient_bag(self, pid, max_segments=None):
        """Returns (spec_bag, prosody_bag, label, pid, gender, speaker_idx) for one speaker."""
        row = self.df[self.df["participant_id"] == pid].iloc[0]
        label = int(row["label"])
        gender = str(row["gender"])
        speaker_idx = -1

        with torch.no_grad():
            self._prepare_participant_data(pid)
            items = self.pid_data_cache[pid]

            if max_segments is not None and len(items) > max_segments:
                indices = random.sample(range(len(items)), max_segments)
            else:
                indices = list(range(len(items)))

            specs = [items[k][0].clone() for k in indices]
            prosodies = [items[k][1].clone() for k in indices]

        return torch.stack(specs), torch.stack(prosodies), label, pid, gender, speaker_idx

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        pid = str(row["participant_id"])
        within_idx = int(row["within_pid_idx"])
        label = int(row["label"])
        gender = str(row["gender"])

        with torch.no_grad():
            self._prepare_participant_data(pid)
            spec, prosody = self.pid_data_cache[pid][within_idx]

        return spec.clone().detach(), prosody.clone().detach(), label, pid, gender, -1


class ItalianPatientBagDataset(Dataset):
    """Subject-level bag wrapper matching PatientBagDataset for zero-shot Attention MIL."""

    def __init__(self, base_dataset, bag_size=25):
        self.base = base_dataset
        self.bag_size = bag_size
        self.pids = sorted(self.base.df["participant_id"].unique().tolist())

    def __len__(self):
        return len(self.pids)

    def __getitem__(self, idx):
        pid = self.pids[idx]
        return self.base.get_patient_bag(pid, max_segments=None)


if __name__ == "__main__":
    ds = ItalianAndroidsDataset(corpus_dir="Androids-Corpus", task="interview", segments_per_patient=25)
    bag_ds = ItalianPatientBagDataset(ds, bag_size=25)
    speakers_df = ds.df.drop_duplicates("participant_id")

    print(f"Loaded Italian Androids-Corpus ({ds.task}): {len(bag_ds)} unique speakers")
    print(f"  Normal (HC): {(speakers_df['label'] == 0).sum()} | Depressed (PT): {(speakers_df['label'] == 1).sum()}")
    print(f"  Gender counts: {speakers_df['gender'].value_counts().to_dict()}")

    spec_bag, pros_bag, label, pid, gender, _ = bag_ds[0]
    print(f"Sample Speaker '{pid}' (label={label}, gender={gender}): spec={tuple(spec_bag.shape)}, prosody={tuple(pros_bag.shape)}")
