import os
import pandas as pd

def verify_dataset_integrity(meta_path='data_daic/metadata.csv', raw_dir='daic_raw'):
    print(f"--- Starting Metadata Verification ---")
    
    # 1. Load the generated metadata
    if not os.path.exists(meta_path):
        print(f"❌ Error: Could not find {meta_path}")
        return
    df_meta = pd.read_csv(meta_path)
    print(f"✅ Loaded metadata with {len(df_meta)} rows and {df_meta['participant_id'].nunique()} participants.")

    # 2. Load the original source CSVs
    raw_files = {
        'train': os.path.join(raw_dir, 'train_split_Depression_AVEC2017.csv'),
        'val': os.path.join(raw_dir, 'dev_split_Depression_AVEC2017.csv'),
        'test': os.path.join(raw_dir, 'full_test_split.csv') # Using full_test_split for ground truth
    }
    
    source_labels = {}
    for expected_split, path in raw_files.items():
        if not os.path.exists(path):
            print(f"⚠️ Warning: Source file {path} not found. Skipping cross-check for {expected_split}.")
            continue
            
        df_source = pd.read_csv(path, skip_blank_lines=True)
        df_source.columns = [str(c).strip().lower() for c in df_source.columns]
        df_source = df_source.dropna(how='all')
        
        pid_col = next((c for c in ['participant_id', 'pid'] if c in df_source.columns), None)
        label_col = next((c for c in ['phq8_binary', 'phq_binary'] if c in df_source.columns), None)
        
        for _, row in df_source.iterrows():
            try:
                pid = int(float(row[pid_col]))
                label = int(float(row[label_col])) if pd.notna(row[label_col]) else 0
                source_labels[pid] = {'split': expected_split, 'label': label}
            except (ValueError, TypeError, KeyError):
                continue

    # 3. Cross-Check every participant in metadata against source
    errors = 0
    checked_participants = 0
    
    for pid, group in df_meta.groupby('participant_id'):
        checked_participants += 1
        meta_split = group['split'].iloc[0]
        meta_label = group['label'].iloc[0]
        
        # Check against source
        if pid in source_labels:
            src_split = source_labels[pid]['split']
            src_label = source_labels[pid]['label']
            
            if meta_split != src_split:
                print(f"❌ Split Mismatch for ID {pid}: Metadata says '{meta_split}', Source says '{src_split}'")
                errors += 1
            if meta_label != src_label:
                print(f"❌ Label Mismatch for ID {pid}: Metadata says '{meta_label}', Source says '{src_label}'")
                errors += 1
        else:
            print(f"⚠️ Warning: ID {pid} found in metadata but not in source CSVs.")
            errors += 1
            
        # Check folder existence
        session_dir = group['session_dir'].iloc[0]
        if not os.path.exists(session_dir):
            print(f"❌ Missing Folder: {session_dir} does not exist on disk!")
            errors += 1
            
        # Check segment count
        if len(group) != 10:
            print(f"❌ Segment Count Error: ID {pid} has {len(group)} segments instead of 10.")
            errors += 1

    # Final Verdict
    print("\n--- Verification Results ---")
    if errors == 0:
        print(f"✅ SUCCESS! All {checked_participants} participants perfectly match the source DAIC-WOZ files.")
        print("✅ Labels are 100% correct.")
        print("✅ Splits (Train/Val/Test) are 100% correct.")
        print("✅ Session folders exist on your disk.")
        print("You are fully clear to proceed with model training!")
    else:
        print(f"❌ FAILED. Found {errors} integrity errors. Do not proceed until fixed.")

if __name__ == '__main__':
    verify_dataset_integrity()