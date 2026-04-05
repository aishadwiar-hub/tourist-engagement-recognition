# Engagement Label Guideline (v1)

Use one label per clip window (recommended window: 5 seconds).

## Classes

1. `high_engagement`
- Visitor is actively interacting with the attraction for most of the clip.
- Typical signs: facing attraction, pointing, taking photos, excited gestures, moving closer.
- Operational rule: active signs appear in more than 60% of the clip duration.

2. `neutral_engagement`
- Visitor is present but interaction level is moderate or unclear.
- Typical signs: short glances, normal walking, limited gesture activity.
- Operational rule: neither high nor disengaged conditions dominate.

3. `disengaged`
- Visitor is mostly not interested in the attraction.
- Typical signs: looking away for long periods, focused on phone, moving away.
- Operational rule: disengaged signs appear in more than 60% of the clip duration.

## Labeling Rules

- Label per clip, not per single frame.
- If uncertain between two classes, use `neutral_engagement`.
- Keep class names exactly the same across all files.
- Do not mix clips from the same person/session across train and test splits.

## Quality Check

- Re-check 10% random clips after annotation.
- If disagreement is frequent, revise this guideline before continuing.
