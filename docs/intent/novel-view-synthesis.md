# Statement of Intent: Novel View Synthesis in the Shot Analysis Pipeline

**Status**: Confirmed  
**Date**: 2026-12-07

## Intent

- **Outcome**: Add photorealistic novel view synthesis to the single-player shot analysis pipeline so users can freely drag 360° around an isolated view of themselves + the basketball at sampled moments (~every 0.5s from start to release), backed by an end-to-end capture-to-cloud data pipeline (while bare 3D meshes continue handling NBA pro comparisons and biomechanics).
- **User**: Individual basketball players reviewing their own shooting mechanics (golf-swing-style analytics: velocity, release point, follow-through), plus the FYP team/evaluators (including hands-on edge hardware work on an NVIDIA Jetson).
- **Why now**: Capturing with 3–4 fixed side/rear cameras leaves major blind spots (such as the front view), and bare 3D meshes alone do not give the photorealistic self-review experience desired.
- **Success**: A 3–4 camera shot synced through the Jetson capture hub processes offline on the university cloud GPU and lets the user freely orbit 360° around the isolated player + basketball across key intervals from start to release, with shooting mechanics clearly legible even from uncaptured angles.
- **Constraint**: 3–4 sparse side/rear phones or webcams, Jetson strictly as capture/sync hub, offline NVS inference on the university cloud GPU, and ~0.5s interval sampling rather than full-framerate 360° reconstruction.
- **Out of scope**: Full-framerate (every-frame) 360° synthesis, real-time NVS inference on the Jetson, full gym/court background reconstruction, multi-player/live-game footage, and photorealistic NVS of NBA pro players.

## Open Questions for Downstream Specification

- End-to-end data pipeline architecture (Jetson ingest → staging/object storage → cloud GPU inference → serving artifacts to the frontend) and how it integrates with consent-aware retention (`none` / `history` / `training`).
- Whether staging tables / intermediate job state tracking are needed and what storage primitives fit best.
- Technology selection across camera sync (Jetson), sparse-view NVS + foreground segmentation (player + basketball), and interactive 360° web viewing.
