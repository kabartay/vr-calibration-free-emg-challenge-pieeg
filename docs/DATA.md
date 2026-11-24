# Data

All numbers below were MEASURED on 2026-11-24 from the files in `data/raw/` (dataset version 2,
29 Oct 2026). Checks that the pipeline relies on are repeated in `tests/adapters/test_sessions.py`.

## Files (`data/raw/`, not in git)

| File | Contents |
|---|---|
| `train/train_1.xlsx` ... `train_28.xlsx` | 28 full sessions, one sheet `multimodal`, 36 columns, 29-44 k rows each |
| `test/test_1.xlsx` ... `test_5.xlsx` | 348 actions, 18 columns |
| `sample_submission.csv` | `action_id,gesture`, 348 rows, `a0000`-`a0347`, all `rest` |

Excel parsing takes about 2.5 s a file, so `python -m aura convert` writes a parquet copy of each file
to `data/parquet/` (59 MB in total) once.

## Training sessions

- Each session is one recording of about 180 s (session 16: 203 s). There is **no participant column**:
  the session number (file number) is the only grouping available.
- One row per EMG sample (`emg_new` is 1 on practically every row). Rates differ by session:
  163-240 rows/s, median about 225.
- `t` is quantised by the device's packets: about 94 distinct values per second at 229 rows/s, so
  several rows share a time stamp. The pipeline uses the row index as the clock when resampling.
- The IMU updates more slowly and is repeated between updates (`imu_new` marks fresh samples):
  about 90-100 Hz in most sessions, about 43-46 Hz in sessions 10, 11, 15, 22, 23 and 24.
- Raw EMG channels carry large offsets and slow drift: per-session channel medians range from about 0
  to 630,000 counts. Sessions 17, 18, 19 and 26 have the same offset on all eight channels; sessions 10,
  11, 15, 22, 23 and 24 (the 45 Hz IMU group) share near-identical small offsets. These look like
  device or firmware signatures; they suggest, but do not prove, that some sessions share a person or
  a device. Session-disjoint validation may therefore leak a person across folds.
- Columns beyond the test's: `optical_new`, `roll`, `pitch`, `yaw`, `label`, `label_source`,
  `optical_class`, `optical_conf`, `optical_present`, `optical_score`, `handedness`, `thumb_curl`,
  `index_curl`, `middle_curl`, `ring_curl`, `pinky_curl`, `pinch`, `openness`, `thumb_up`. None of them
  may be a model input (rules; COMPETITION.md).

### The recording protocol

All sessions follow one fixed guided sequence of 75 segments (session 25 lacks one rest):

```
rFrFrFrrFrFrrFrrOrOrOrrOrOrrOrrPrPrPrrPrPrrPrrIrIrIrrIrIrrIrrTrTrTrrTrTrrTr
r rest  F fist  O open  P pinch  I point  T thumb-up
```

| Segment kind | Count per session | Duration (median, range) |
|---|---|---|
| gesture (each of 5 gestures) | 6 | 2.97 s (2.80-3.08; one point at 1.92) |
| long rest | 30 | 1.55 s |
| short rest | 15 | 0.75 s (0.61-0.8) |

`label_source`: `guided` (about 84% of rows; the segments above), `optical` (camera-detected, mostly
`open`) and `none` (transitions). Only guided rows correspond to test actions (data page).

Segments of at least 1.2 s number exactly 60 per session (59 in session 25): 30 long rests and
30 gestures. In total 1,679: 839 rest and 168 of each gesture.

## Test files

| File | Actions | Rows/s (median) | IMU Hz | EMG std (median over channels) |
|---|---|---|---|---|
| test_1 | 60 | 221 | 92 | ~57 |
| test_2 | 58 | 250 | 104 | ~190 |
| test_3 | 110 | 245 | 45 | ~48 |
| test_4 | 60 | 232 | 97 | ~50 |
| test_5 | 60 | 250 | 92 | ~110 |

- 60 actions per file matches the 60 segments of at least 1.2 s per training session; test_3 looks like
  two sessions (110 actions, 45 Hz IMU like the training group above). So the test set very likely holds
  about 50% rest and 10% of each gesture, one action per long rest or gesture segment.
- Action ids are shuffled across files (file 1 holds a0003, a0008, a0019, ...), so the order of ids
  carries no information about the protocol sequence.
- Durations 1.24-1.399 s, 206-344 rows. Means are zero to rounding on every channel.
- Where inside a 3 s gesture segment the 1.4 s window was cut is not stated; DESIGN tracks how we
  estimate it.
- EMG amplitude differs about fourfold between test files, a first sign of the person/placement
  shift the competition is about.
