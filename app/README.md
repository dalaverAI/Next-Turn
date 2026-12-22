# Next Turn phone app (step 1)

A very basic phone web app: film a skier (or upload a video), see the body tracked,
get an approximate score (0 to 90%) and 3 tips, each with an exercise.

- Works in Chrome on Android (Samsung) and Safari on iPhone. "Add to Home screen" makes it behave like an app.
- Everything runs on the phone. The body tracker is MediaPipe Pose Landmarker (full model),
  loaded once from jsDelivr and Google Storage, then cached by `sw.js`.
- No build step: plain HTML, CSS and JavaScript modules.

## Files

| File | What it does |
| --- | --- |
| `index.html`, `style.css` | The four screens: home, camera, analysing, results |
| `app.js` | Camera and recording, upload, running the tracker frame by frame, drawing the skeleton |
| `analysis.js` | Body measurements per frame, the score and the 3 tips (pure functions) |
| `sw.js`, `manifest.webmanifest`, `icons/` | Install to home screen and offline cache |

## How the score works (first version, not checked by an instructor)

Six checks from body points only (the ski lines are not reliable yet):
knee and ankle bend, hips centred over the feet, stance width (front/back view only),
hands forward, quiet upper body, looking ahead. Each check scores 0 to 1; the score is
their average times 90. The three weakest checks become the tips.
If the skier is visible in fewer than 30% of frames, the app asks for a closer video instead of scoring.

## Run locally

```
cd app && python3 -m http.server 8000
```

Open http://localhost:8000. The camera needs `localhost` or HTTPS.

## Publish

`.github/workflows/pages.yml` deploys `app/` to GitHub Pages on every push to `main`
(one-time: Settings > Pages > Source: GitHub Actions).
