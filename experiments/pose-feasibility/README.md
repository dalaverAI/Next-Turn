# Pose feasibility test (plan step 3)

Can off-the-shelf software follow a skier in ordinary phone video well enough
to coach from? This folder is a small, throwaway-quality test that answers
that on three clips. It is not product code.

## What it tracks

| Part | How | Shown as |
|---|---|---|
| The skier (one person among others) | EfficientDet-Lite2 person detector, run on an enlarged window around the last position; tracked forward and backward from a start frame | white box |
| Head, shoulders, elbows, hands, hips, knees, ankles, heels, toes | MediaPipe Pose Landmarker (heavy), 33 points, run on a square crop around the skier; smoothed with a One Euro filter | skeleton (orange = upper body, green = lower body, blue rings = hands) |
| Looking direction | Goggles hide the eyes, so this is **head direction**: nose relative to the ears in the model's rough 3D points. Yaw (left/right) and pitch (down/up) | yellow arrow, plus a top-down compass with chest (orange) and head (yellow) |
| Poles and pole plants | No common model knows ski poles. Each pole is the longest thin straight line leaving the hand: rays are cast from around the hand and checked for a line that differs from the pixels on both sides (dark legs it crosses are skipped). Left/right swaps of the pose are undone by continuity. A plant = tip down at boot level AND fixed in the snow: over about 0.2 s it moves much less on the snow than the boots do (snow motion = picture motion minus the camera pan, measured from background corners). A tip that is down but travels with the skier is "low, moving with skier" (carried low or dragged). With a plain background (fog) the camera pan can't be measured, so those touch-downs are left unjudged. Each plant is placed in the turn using the sideways lean of the hips over the feet, which flips side at each edge change | pink-violet line per pole; red dot = planted |
| Skis | Pose models have no ski points. A segmentation model trained on COCO, which has a "skis" class (Ultralytics YOLO11-L-seg), outlines the skis around the boots; the outline is split into one line per boot | a line per ski along the outlined ski, green = parallel (< 8°), amber = slightly off (8–16°), red = not parallel (> 16°) |

The summary lists every pole plant with its time and where in the turn it
fell (`turn_position` 0 = edge change at the start of the turn, 1 = edge
change at its end; "at the edge change" when within 20% of either end).

Numbers per frame (`*_frames.csv`): head turn vs chest, head pitch, head tilt,
shoulder and hip tilt, shoulder-hip twist, spine lean, each hand's position
(ahead of chest and above hips, in shoulder widths), hip, knee and ankle bend
per leg, stance width, each ski's angle and the angle between the skis.

## Run it

```bash
pip install -r requirements.txt        # Linux also needs: apt-get install libegl1
python run.py CLIP.mp4 out/ --start-frame 100                     # largest person
python run.py CLIP.mp4 out/ --start-frame 120 --target 0.58,0.42  # tap point, fractions of the frame
```

Models download into `models/` on first run. Constant frame rate input is
best; screen recordings were first converted with
`ffmpeg -i in.mp4 -vf "crop=...,fps=30" -an out.mp4` to remove black bars.

`--hide-graphics` paints over bright coloured overlays drawn into the video
(like the snowplough clip's guide line) before looking for poles. It is off by
default because it would also hide brightly coloured poles.

`--reuse` skips tracking, pose and ski outlines and reuses the saved
`*_raw.npz` and `*_skimasks.npz`, for quick changes to the ski lines, numbers
or drawing.

**Licence note:** the ski model (Ultralytics YOLO11) is AGPL-3.0. Fine for
this private test; a product would need an Ultralytics licence or a
differently licensed model. MediaPipe is Apache-2.0.

## Files

- `tracking.py` finds and follows the skier
- `pose.py` body points and smoothing
- `poles.py` poles, pole tips and plants
- `skis.py` ski outlines, one line per ski, and the parallel check
- `metrics.py` angles and positions from the points
- `run.py` runs everything and writes the video, CSV and summary

## Results on the first three clips (2026-12-21)

Clips were screen recordings of public YouTube videos, used privately for
this test only and not stored in this repository.

| | Snowplough (14 s, skier large) | Drill (21 s, skier medium, others behind) | Carving (10 s, skier tiny until the end) |
|---|---|---|---|
| Skier followed | 100% of frames | 100% | 100% |
| Body pose found | 99.8% | 100% | 94%, but only 16% of frames have the skier big enough (≥ 90 px) to trust |
| Median skier height | 574 px | 271 px | 52 px |
| Point jitter (after smoothing) | 0.17% of body height | 0.88% | 3.4% |
| Ski check, first version (edges in the snow) | wedge read as not parallel in 74% of frames (the wedge is always there, so the other 26% are misses) | parallel in 55%, slightly off 19%, wrongly not parallel 21% | not usable |
| Ski check, current version (ski outlines) | wedge read in 96% of frames, never called parallel; 4% unknown | parallel 77%, slightly off 6%, wrongly not parallel 6%, unknown 11% | parallel in the last second (12% of frames), rest unknown because the skier is too small |

Poles (added later): the drill skier's poles were found in 46% (left) and
20% (right) of frames; when found, the line was on the pole in most stills
checked. Faint, motion-blurred poles are missed. 14 plants were found in the
drill clip; turn position is a rough estimate. In the snowplough clip (no
poles) false poles appeared almost only under the YouTube player buttons in
the first 3 seconds.

Checked by eye on stills every 0.5–2 s: in the snowplough and drill clips the
hips, knees, ankles, shoulders, head and hands stayed on the skier
throughout. In the carving clip the skeleton is often wrong while the skier
is under about 90 px tall.

Known limits: 3D angles come from one camera and are rough (good for trends
within a clip, not exact degrees); the shoulder-hip twist has a fixed offset
of about 20° in the snowplough clip; head direction is not eye direction;
from a pure side view the two skis overlap and are reported as parallel when
the other boot sits on the first ski's line; a ski pointing straight at the
camera shows as a short blob and is sometimes missed; ski shadows are
occasionally outlined as skis.

## Ski camp clips (2026-12-22)

Seven clips from a ski camp (two were the same file; two were long coaching
videos with pauses, of which the two longest moving parts each were used).
Filmed from below the skier at 960x540. Not stored in this repository.

| Clip | Skier height | Body | Skis: parallel / wrongly "not parallel" / unknown | Poles found (L / R) |
|---|---|---|---|---|
| 1 (= 2) | 226 px | good; a few frames with hands on the body | 72% / 1% / 22% | 55% / 55% |
| 3, part a (slow motion) | 226 px | very good | 76% / 7% / 10% | 59% / 67% |
| 3, part b | 314 px | very good | 86% / 0% / 14% | 73% / 86% |
| 4 (480x270) | 73 px | poor: too small two thirds of the time | mostly unknown | ~10% |
| 5 | 244 px | good; legs mixed up in some side-on frames | 66% / 5% / 18% | 53% / 73% |
| 6, part a (side view) | 180 px | good | 82% / 3% / 2%; ski shadows sometimes outlined | 76% / 51% |
| 6, part b | 198 px | good | 54% / 18% / 19% | 47% / 81% |
| 7 | 274 px | good | 72% / 4% / 12% | 44% / 41% |

Edge changes were found every ~2.5-3 s in clips 1, 5 and 7, matching the turn
rhythm. Pole plants are over-counted (32 in clip 1 for 11 edge changes): a
pole hanging low near the snow also counts, so plants need a stillness check
next.

### Pole plants, second version (2026-12-22)

With the ray-scan pole finder, poles are found in 91-99% of frames on the
camp clips (was 41-86%) and 82% / 68% on the drill clip (was 46% / 20%).
With the stillness rule, almost every tip-down on the camp and drill clips
turns out to be a pole carried low or dragged, which matches the stills
checked by eye (clip 5, drill). A clip with clear, deliberate pole plants is
still needed to show the rule catches real ones. Clip 1 is foggy, so about a
third of its touch-downs can't be judged. A follow camera (the filmer skiing
behind) breaks the stillness check, because the background moves with depth.
