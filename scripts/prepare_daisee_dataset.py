import os
import csv

# Paths
daisee_dir = os.path.abspath("DAiSEE")
labels_dir = os.path.join(daisee_dir, "Labels")
dataset_dir = os.path.join(daisee_dir, "DataSet")

output_csv = os.path.abspath("dataset/engagement_seq/metadata_daisee_3class.csv")
os.makedirs(os.path.dirname(output_csv), exist_ok=True)

# DAiSEE to 3-class mapping
def map_label(score):
    score = int(score)
    if score == 0:
        return "disengaged"
    elif score == 1:
        return "neutral_engagement"
    elif score >= 2:
        return "high_engagement"
    return "unknown"

splits = {
    "Train": "train",
    "Validation": "val",
    "Test": "test"
}

with open(output_csv, "w", newline='') as out_f:
    writer = csv.writer(out_f)
    writer.writerow(["clip_path", "label", "split", "location", "time_of_day", "crowd_level", "subject_id", "notes"])

    for split_daisee, split_our in splits.items():
        label_csv = os.path.join(labels_dir, f"{split_daisee}Labels.csv")
        
        if not os.path.exists(label_csv):
            print(f"Warning: {label_csv} not found.")
            continue
            
        with open(label_csv, "r") as in_f:
            reader = csv.reader(in_f)
            header = next(reader)
            
            # Find column indices
            clip_idx = next(i for i, h in enumerate(header) if "ClipID" in h)
            eng_idx = next(i for i, h in enumerate(header) if "Engagement" in h)
            
            for row in reader:
                if len(row) <= max(clip_idx, eng_idx):
                    continue
                    
                clip_id = row[clip_idx].strip()
                engagement_score = row[eng_idx].strip()
                
                if not clip_id or not engagement_score.isdigit():
                    continue
                    
                label = map_label(engagement_score)
                
                # Resolve path: DataSet/{Split}/{SubjectID}/{ClipIDnoExt}/{ClipID}
                subject_id = clip_id[:6]
                clip_id_no_ext = clip_id.split('.')[0]
                
                video_path = os.path.join(dataset_dir, split_daisee, subject_id, clip_id_no_ext, clip_id)
                
                if not os.path.exists(video_path):
                    # Try uppercase extension or .mp4
                    alt_path_mp4 = video_path.replace(".avi", ".mp4")
                    alt_path_AVI = video_path.replace(".avi", ".AVI")
                    
                    if os.path.exists(alt_path_mp4):
                        video_path = alt_path_mp4
                    elif os.path.exists(alt_path_AVI):
                        video_path = alt_path_AVI
                    else:
                        print(f"Missing file: {video_path}")
                        continue
                
                writer.writerow([
                    video_path,
                    label,
                    split_our,
                    "DAiSEE",
                    "n/a",
                    "1",
                    subject_id,
                    f"DAiSEE_score:{engagement_score}"
                ])

print(f"Dataset preparation complete! Metadata saved to: {output_csv}")
