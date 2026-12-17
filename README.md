# KABE POSE! (カベ・ポーズ！)

A 3D Japanese *Hole in the Wall* game powered by **Three.js** and local real-time **MediaPipe Pose** webcam tracking.

**Play Live:** https://mycresta.github.io/kabe-pose/

## Features
- **100% Client-Side Webcam Pose Tracking:** Runs MediaPipe `PoseLandmarker` locally via WebAssembly — no backend server, no data leaves your browser.
- **Full-Body & Desk Modes:** Play standing up for full-body poses (Starfish, Sumo, Crane Balance, Ninja Lunge) or seated at your desk using Upper-Body mode.
- **Real 3D Extruded Foam Cutouts:** Marching Squares SDF wall builder with live green/red silhouette alignment projected directly onto the oncoming wall.
- **Ghost Suit & TV Studio Stage:** Translucent metallic silver contestant (`👻` toggle), elevated camera, confetti bursts, and a splash pool knockout on fail.

## Local Development
```bash
npm install
npm run dev
```
