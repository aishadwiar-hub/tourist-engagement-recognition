# Start Here (Mini Plan)

## Goal
Build two comparable models:
- Model A: YOLO-only baseline
- Model B: YOLO + LSTM

## Step Order

1. Finalize labels
- Confirm `high_engagement`, `neutral_engagement`, `disengaged`.

2. Prepare mini dataset first
- 15 to 30 short clips (5 to 15 seconds each).
- Fill `dataset/engagement_seq/metadata_template.csv`.

3. Build baseline (Model A)
- Run YOLO per frame.
- Aggregate frame-level detections into one clip-level prediction with simple rules.

4. Build proposed model (Model B)
- Extract per-frame numeric features from YOLO + tracking output.
- Form temporal sequences (for example: T=16).
- Train LSTM for 3-class engagement classification.

5. Compare
- Use Macro F1 and confusion matrix.
- Report where Model B improves over Model A.

## First 3-Day Checklist

Day 1:
- Label guideline finalized.
- 15+ clips collected.

Day 2:
- Metadata completed.
- Baseline script runs end-to-end.

Day 3:
- Baseline metrics recorded.
- Start feature extraction for LSTM input.
