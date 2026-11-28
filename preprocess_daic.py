import os
import glob
import pandas as pd

def parse_gender(val):
    if pd.isna(val):
        return 'UNKNOWN'
    val_str = str(val).strip().upper()
    if val_str in ['1', '1.0', 'M', 'MALE']:
        return 'M'
    elif val_str in ['0', '0.0', 'F', 'FEMALE']:
        return 'F'
    return 'UNKNOWN'

def build_metadata(raw_dir='daic_raw', output_csv='data_daic/metadata.csv', num_segments=25):
    os.makedirs(os.path.dirname(output_csv) if os.path.dirname(output_csv) else '.', exist_ok=True)
    
    split_files = {
        'train': ['train_split_Depression_AVEC2017.csv', 'train_split.csv'],
        'val': ['dev_split_Depression_AVEC2017.csv', 'dev_split.csv', 'val_split.csv'],
        'test': ['full_test_split.csv', 'test_split_Depression_AVEC2017.csv', 'test_split.csv']
    }
    
    participant_info = {}
    
    print("--- Reading Split CSV Files ---")
    for split_type, filenames in split_files.items():
        csv_path = None
        for fn in filenames:
            possible_paths = [os.path.join(raw_dir, fn), fn, os.path.join('data_daic', fn)]
            for p in possible_paths:
                if os.path.exists(p):
                    csv_path = p
                    break
            if csv_path:
                break
                
        if not csv_path:
            continue
            
        df_split = pd.read_csv(csv_path)
        df_split.columns = [str(c).strip() for c in df_split.columns]
        
        pid_col = next((c for c in df_split.columns if c.lower() in ['participant_id', 'pid']), None)
        label_col = next((c for c in df_split.columns if c.lower() in ['phq8_binary', 'phq_binary', 'label']), None)
        gender_col = next((c for c in df_split.columns if c.lower() == 'gender'), None)
        
        if not pid_col or not label_col:
            continue
            
        for _, row in df_split.iterrows():
            if pd.isna(row[pid_col]):
                continue
            try:
                pid = int(float(row[pid_col]))
                label = int(float(row[label_col]))
                gender = parse_gender(row[gender_col]) if gender_col else 'UNKNOWN'
                participant_info[pid] = {'split': split_type, 'label': label, 'gender': gender}
            except (ValueError, TypeError):
                continue

    # Locate participant folders
    search_dirs = [raw_dir, '.']
    session_folders = {}
    for s_dir in search_dirs:
        if os.path.exists(s_dir):
            for item in os.listdir(s_dir):
                item_path = os.path.join(s_dir, item)
                if os.path.isdir(item_path) and item.endswith('_P'):
                    try:
                        pid = int(item.replace('_P', ''))
                        session_folders[pid] = item_path
                    except ValueError:
                        continue

    metadata_rows = []
    for pid in sorted(participant_info.keys()):
        if pid not in session_folders:
            continue
        session_dir = session_folders[pid]
        wav_files = glob.glob(os.path.join(session_dir, "*.wav"))
        if not wav_files:
            continue
            
        for seg_id in range(num_segments):
            metadata_rows.append({
                'participant_id': pid,
                'session_dir': session_dir,
                'segment_id': seg_id,
                'split': participant_info[pid]['split'],
                'label': participant_info[pid]['label'],
                'gender': participant_info[pid]['gender']
            })

    df_metadata = pd.DataFrame(metadata_rows)
    df_metadata.to_csv(output_csv, index=False)
    df_metadata.to_csv('metadata.csv', index=False)

    print(f"✅ Generated {len(df_metadata)} total segment samples across {df_metadata['participant_id'].nunique()} participants (25 segments/patient).")

if __name__ == '__main__':
    build_metadata()