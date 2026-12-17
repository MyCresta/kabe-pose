import {
  FilesetResolver,
  PoseLandmarker,
  type NormalizedLandmark,
} from '@mediapipe/tasks-vision';
import {
  type BodyPose,
  type InputSource,
  type JointName,
  type TrackerState,
  type TrackingMode,
  WALL_HEIGHT,
  WALL_WIDTH,
  clonePose,
  createNeutralPose,
} from './types';
import { PlayerLock, visible } from './playerLock';

// MediaPipe Pose landmark indices
const LM = {
  NOSE: 0,
  LEFT_EAR: 7,
  RIGHT_EAR: 8,
  LEFT_SHOULDER: 11,
  RIGHT_SHOULDER: 12,
  LEFT_ELBOW: 13,
  RIGHT_ELBOW: 14,
  LEFT_WRIST: 15,
  RIGHT_WRIST: 16,
  LEFT_HIP: 23,
  RIGHT_HIP: 24,
  LEFT_KNEE: 25,
  RIGHT_KNEE: 26,
  LEFT_ANKLE: 27,
  RIGHT_ANKLE: 28,
} as const;

interface CalibrationData {
  initialized: boolean;
  /** Normalized y-units per 1 meter */
  normPerMeter: number;
  /** Normalized y coordinate of floor (full-body) */
  floorY: number;
  /** Normalized y coordinate of neutral neck/shoulders (upper-body) */
  neutralNeckY: number;
  /** Aspect-corrected horizontal center offset */
  centerAx: number;
}

export class PoseTracker {
  private vision: Awaited<ReturnType<typeof FilesetResolver.forVisionTasks>> | null = null;
  private landmarker: PoseLandmarker | null = null;
  private readonly player = new PlayerLock();
  private videoEl: HTMLVideoElement | null = null;
  private stream: MediaStream | null = null;
  private lastVideoTime = -1;
  private lastInferMs = 0;
  private lastPlayerMs = -Infinity;
  private hasNewVideoFrame = false;
  private vfcHandle: number | null = null;
  private slowGpuFrames = 0;
  private lastDetectTimestampMs = 0;
  private consecutiveDetectErrors = 0;
  private activeDelegate: 'GPU' | 'CPU' = 'GPU';
  private initializingModel = false;

  private source: InputSource = 'webcam';
  private mode: TrackingMode = 'full-body';
  private smoothedPose: BodyPose = createNeutralPose();
  private demoTargetPose: BodyPose = createNeutralPose();
  private demoOffset = { x: 0, y: 0 };
  private demoTime = 0;

  private calibration: CalibrationData = {
    initialized: false,
    normPerMeter: 0.45,
    floorY: 0.90,
    neutralNeckY: 0.42,
    centerAx: 0,
  };

  private state: TrackerState = {
    source: 'webcam',
    mode: 'full-body',
    ready: false,
    cameraActive: false,
    personDetected: false,
    visibilityScore: 0,
    calibrated: false,
    error: null,
    statusText: 'Ready to start webcam',
    pose: createNeutralPose(),
    rawMirroredLandmarks: null,
  };

  public getState(): TrackerState {
    return this.state;
  }

  public getMode(): TrackingMode {
    return this.mode;
  }

  public getSource(): InputSource {
    return this.source;
  }

  public setMode(mode: TrackingMode): void {
    if (this.mode === mode) return;
    this.mode = mode;
    this.state.mode = mode;
    // Reset auto-calibration so new mode calibrates cleanly
    this.calibration.initialized = false;
    this.state.calibrated = false;
  }

  public setSource(source: InputSource): void {
    this.source = source;
    this.state.source = source;
    if (source === 'demo') {
      this.state.ready = true;
      this.state.personDetected = true;
      this.state.visibilityScore = 1;
      this.state.calibrated = true;
      this.state.error = null;
      this.state.statusText = 'Demo Puppeteer Mode (Keyboard / Presets)';
    } else {
      this.state.statusText = this.state.cameraActive
        ? 'Tracking webcam...'
        : 'Camera not started';
    }
  }

  public setDemoPose(pose: BodyPose): void {
    this.demoTargetPose = clonePose(pose);
    this.demoOffset.x = 0;
    this.demoOffset.y = 0;
  }

  public shiftDemoOffset(dx: number, dy: number): void {
    this.demoOffset.x = Math.max(-1.2, Math.min(1.2, this.demoOffset.x + dx));
    this.demoOffset.y = Math.max(-0.55, Math.min(0.4, this.demoOffset.y + dy));
  }

  public resetCalibration(): void {
    this.calibration.initialized = false;
    this.state.calibrated = false;
  }

  public async ensureModelLoaded(forceCpu = false): Promise<void> {
    if ((this.landmarker && !forceCpu) || this.initializingModel) return;
    this.initializingModel = true;
    this.state.statusText = forceCpu
      ? 'Switching Pose AI to safe CPU mode...'
      : 'Loading MediaPipe Pose AI model...';

    try {
      const base = import.meta.env.BASE_URL;
      // Reuse the WASM fileset — calling forVisionTasks() a second time mid-session can corrupt MediaPipe's Emscripten runtime!
      if (!this.vision) {
        this.vision = await FilesetResolver.forVisionTasks(`${base}wasm`);
      }
      const vision = this.vision;
      const createWithDelegate = async (delegate: 'GPU' | 'CPU') => {
        const instance = await PoseLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: `${base}models/pose_landmarker_lite.task`,
            delegate,
          },
          runningMode: 'VIDEO',
          numPoses: 2,
          minPoseDetectionConfidence: 0.32,
          minPosePresenceConfidence: 0.45,
          minTrackingConfidence: 0.45,
        });
        this.activeDelegate = delegate;
        return instance;
      };

      const isFirefox = /firefox/i.test(navigator.userAgent);
      let nextLandmarker: PoseLandmarker;
      if (forceCpu || isFirefox) {
        nextLandmarker = await createWithDelegate('CPU');
      } else {
        try {
          nextLandmarker = await createWithDelegate('GPU');
        } catch {
          nextLandmarker = await createWithDelegate('CPU');
        }
      }

      // Only swap & close old landmarker AFTER the new one is cleanly built!
      const prev = this.landmarker;
      this.landmarker = nextLandmarker;
      if (prev) {
        try {
          prev.close();
        } catch {
          // ignore close errors
        }
      }

      this.consecutiveDetectErrors = 0;
      this.slowGpuFrames = 0;
      this.state.ready = true;
      this.state.error = null;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      // Keep any existing working landmarker alive if a fallback reload failed
      if (!this.landmarker) {
        this.state.error = `Failed to load Pose AI: ${msg}`;
        this.state.statusText = this.state.error;
        throw err;
      }
      console.warn('PoseTracker fallback reload failed, keeping active tracker:', err);
    } finally {
      this.initializingModel = false;
    }
  }

  public async startWebcam(videoEl: HTMLVideoElement): Promise<boolean> {
    this.videoEl = videoEl;
    this.source = 'webcam';
    this.state.source = 'webcam';
    this.state.error = null;
    this.state.statusText = 'Requesting camera permission...';

    try {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        throw new Error('Webcam API not available in this browser context.');
      }

      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 360 },
          frameRate: { ideal: 30 },
          facingMode: 'user',
        },
        audio: false,
      });

      this.stream = stream;
      videoEl.srcObject = stream;
      videoEl.playsInline = true;
      videoEl.muted = true;
      await videoEl.play();

      // Keep the preview and normalized overlay in the same camera coordinates.
      videoEl.parentElement!.style.aspectRatio = `${videoEl.videoWidth} / ${videoEl.videoHeight}`;

      this.startVideoFramePump(videoEl);
      this.state.cameraActive = true;
      await this.ensureModelLoaded();
      this.resetCalibration();
      this.state.statusText = 'Camera live — step into view!';
      return true;
    } catch (err) {
      this.stopWebcam();
      const msg = err instanceof Error ? err.message : String(err);
      this.state.error = msg;
      this.state.statusText = `Camera unavailable: ${msg}`;
      return false;
    }
  }

  private startVideoFramePump(videoEl: HTMLVideoElement): void {
    this.stopVideoFramePump();
    this.player.reset();
    this.lastPlayerMs = -Infinity;
    this.lastVideoTime = -1;
    this.lastInferMs = 0;
    this.hasNewVideoFrame = false;
    const vAny = videoEl as HTMLVideoElement & {
      requestVideoFrameCallback?: (cb: () => void) => number;
    };
    if (typeof vAny.requestVideoFrameCallback === 'function') {
      const onFrame = () => {
        this.hasNewVideoFrame = true;
        if (this.videoEl === videoEl && this.stream) {
          this.vfcHandle = vAny.requestVideoFrameCallback!(onFrame);
        }
      };
      this.vfcHandle = vAny.requestVideoFrameCallback(onFrame);
    }
  }

  private stopVideoFramePump(): void {
    if (this.vfcHandle !== null && this.videoEl) {
      const vAny = this.videoEl as HTMLVideoElement & {
        cancelVideoFrameCallback?: (handle: number) => void;
      };
      if (typeof vAny.cancelVideoFrameCallback === 'function') {
        try {
          vAny.cancelVideoFrameCallback(this.vfcHandle);
        } catch {
          // ignore
        }
      }
    }
    this.vfcHandle = null;
    this.hasNewVideoFrame = false;
  }

  public stopWebcam(): void {
    this.stopVideoFramePump();
    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        track.stop();
      }
      this.stream = null;
    }
    if (this.videoEl) {
      this.videoEl.srcObject = null;
    }
    this.state.cameraActive = false;
    this.state.personDetected = false;
    this.state.rawMirroredLandmarks = null;
  }

  public update(dt: number, nowMs: number): TrackerState {
    if (this.source === 'demo') {
      this.updateDemoPose(dt);
      this.state.pose = clonePose(this.smoothedPose);
      return this.state;
    }

    if (this.state.personDetected && nowMs - this.lastPlayerMs > 200) this.clearDetection();
    if (
      !this.landmarker ||
      !this.videoEl ||
      !this.state.cameraActive ||
      this.videoEl.readyState < 2 ||
      this.videoEl.videoWidth <= 0 ||
      this.videoEl.videoHeight <= 0
    ) {
      this.state.pose = clonePose(this.smoothedPose);
      return this.state;
    }

    const videoTime = this.videoEl.currentTime;
    const usesVfc = this.vfcHandle !== null;
    const shouldInfer = usesVfc
      ? this.hasNewVideoFrame
      : videoTime !== this.lastVideoTime;

    if (shouldInfer) {
      this.hasNewVideoFrame = false;
      this.lastVideoTime = videoTime;
      // Filters and velocities run on camera time, independent of display refresh.
      const frameDt = Math.min(0.15, (nowMs - this.lastInferMs) / 1000);
      this.lastInferMs = nowMs;
      // MediaPipe requires strictly increasing integer timestamps in VIDEO mode
      const ts = Math.max(this.lastDetectTimestampMs + 1, Math.floor(nowMs));
      this.lastDetectTimestampMs = ts;

      try {
        const t0 = performance.now();
        const result = this.landmarker.detectForVideo(this.videoEl, ts);
        const inferMs = performance.now() - t0;
        this.consecutiveDetectErrors = 0;

        if (this.activeDelegate === 'GPU') {
          // Only fall back to CPU on severe, sustained GPU stalls (>140ms for 25 straight frames)
          // so normal 3D wall-spawn or shadow spikes never trigger a mid-match reload!
          if (inferMs > 140) {
            this.slowGpuFrames += 1;
            if (this.slowGpuFrames >= 25) {
              this.slowGpuFrames = 0;
              void this.ensureModelLoaded(true);
            }
          } else {
            this.slowGpuFrames = 0;
          }
        }

        const lms = this.player.select(result.landmarks, nowMs);
        if (lms) {
          this.processLandmarks(lms, frameDt);
          this.lastPlayerMs = nowMs;
        } else {
          this.clearDetection();
        }
      } catch (err) {
        this.consecutiveDetectErrors += 1;
        console.warn('PoseTracker detectForVideo error:', err);
        if (this.consecutiveDetectErrors >= 3 && this.activeDelegate === 'GPU') {
          // Recover automatically by switching from GPU WebGL delegate to CPU
          void this.ensureModelLoaded(true);
        }
      }
    }

    this.state.pose = clonePose(this.smoothedPose);
    return this.state;
  }

  private clearDetection(): void {
    this.state.personDetected = false;
    this.state.rawMirroredLandmarks = null;
    this.state.visibilityScore = 0;
    this.state.statusText = 'Center yourself with both shoulders in view';
  }

  private updateDemoPose(dt: number): void {
    this.demoTime += dt;
    const breath = Math.sin(this.demoTime * 2.6) * 0.015;
    const sway = Math.sin(this.demoTime * 1.4) * 0.012;
    const blend = 1 - Math.exp(-11 * dt);

    for (const k of Object.keys(this.smoothedPose) as JointName[]) {
      const target = this.demoTargetPose[k];
      const isUpper =
        k !== 'leftAnkle' && k !== 'rightAnkle' && k !== 'leftKnee' && k !== 'rightKnee';
      const tx = target.x + this.demoOffset.x + (isUpper ? sway : 0);
      const ty = Math.max(
        0.06,
        target.y +
          (k === 'leftAnkle' || k === 'rightAnkle' ? 0 : this.demoOffset.y) +
          (isUpper ? breath : 0)
      );
      this.smoothedPose[k].x += (tx - this.smoothedPose[k].x) * blend;
      this.smoothedPose[k].y += (ty - this.smoothedPose[k].y) * blend;
    }
  }

  private processLandmarks(lms: NormalizedLandmark[], dt: number): void {
    const vw = this.videoEl?.videoWidth || 640;
    const vh = this.videoEl?.videoHeight || 480;
    const aspect = vw / vh;

    // Save mirrored raw landmarks for PiP skeleton visualization
    this.state.rawMirroredLandmarks = lms.map((p) => ({
      x: 1 - p.x,
      y: p.y,
      visibility: p.visibility ?? 0.9,
    }));

    // Helper: mirrored aspect-corrected coordinates
    const pt = (idx: number) => {
      const p = lms[idx];
      const mx = 1 - p.x;
      return {
        ax: (mx - 0.5) * aspect,
        y: p.y,
        vis: p.visibility ?? 0.9,
      };
    };

    const nose = pt(LM.NOSE);
    const lSh = pt(LM.LEFT_SHOULDER);
    const rSh = pt(LM.RIGHT_SHOULDER);
    const lEl = pt(LM.LEFT_ELBOW);
    const rEl = pt(LM.RIGHT_ELBOW);
    const lWr = pt(LM.LEFT_WRIST);
    const rWr = pt(LM.RIGHT_WRIST);
    const lHip = pt(LM.LEFT_HIP);
    const rHip = pt(LM.RIGHT_HIP);
    const lKn = pt(LM.LEFT_KNEE);
    const rKn = pt(LM.RIGHT_KNEE);
    const lAn = pt(LM.LEFT_ANKLE);
    const rAn = pt(LM.RIGHT_ANKLE);

    const neckRaw = {
      ax: (lSh.ax + rSh.ax) * 0.5,
      y: (lSh.y + rSh.y) * 0.5,
    };
    const pelvisRaw = {
      ax: (lHip.ax + rHip.ax) * 0.5,
      y: (lHip.y + rHip.y) * 0.5,
    };

    const upperVis =
      (nose.vis + lSh.vis + rSh.vis + lEl.vis + rEl.vis + lWr.vis + rWr.vis) / 7;
    const lowerVis = (lHip.vis + rHip.vis + lKn.vis + rKn.vis + lAn.vis + rAn.vis) / 6;

    this.state.personDetected = true;
    this.state.visibilityScore =
      this.mode === 'full-body' ? upperVis * 0.5 + lowerVis * 0.5 : upperVis;

    const shoulderWidth = Math.hypot(rSh.ax - lSh.ax, rSh.y - lSh.y);
    const torsoLen = Math.hypot(neckRaw.ax - pelvisRaw.ax, neckRaw.y - pelvisRaw.y);
    const anklesVisible =
      visible(lms[LM.LEFT_ANKLE]) &&
      visible(lms[LM.RIGHT_ANKLE]) &&
      lAn.y > 0.45 &&
      lAn.y < 0.99 &&
      rAn.y > 0.45 &&
      rAn.y < 0.99;
    const hipsVisible = visible(lms[LM.LEFT_HIP]) && visible(lms[LM.RIGHT_HIP]) && pelvisRaw.y < 0.95;
    const tooCloseToLens = shoulderWidth > 0.62 || neckRaw.y < 0.04;

    // Auto-calibrate & gently adapt ONLY when standing upright with both feet level (never while holding a pose!)
    if (this.mode === 'full-body') {
      if (anklesVisible && hipsVisible && !tooCloseToLens && torsoLen > 0.055 && torsoLen < 0.48) {
        const lowestAnkleY = Math.max(lAn.y, rAn.y);
        const span = Math.max(0.18, lowestAnkleY - neckRaw.y);
        const targetScale = clamp(span / 1.42, 0.16, 0.85);
        const targetFloor = clamp(lowestAnkleY, 0.58, 0.98);

        const uprightRatio = span / torsoLen;
        const feetLevel = Math.abs(lAn.y - rAn.y) < 0.045;
        const standing = uprightRatio > 2.15 && uprightRatio < 3.5 && feetLevel;
        if (!this.calibration.initialized && standing) {
          this.calibration.normPerMeter = targetScale;
          this.calibration.floorY = targetFloor;
          this.calibration.centerAx = 0;
          this.calibration.initialized = true;
          this.state.calibrated = true;
        } else if (this.calibration.initialized && standing) {
          if (lWr.y > neckRaw.y && rWr.y > neckRaw.y) {
            const adapt = 1 - Math.exp(-0.35 * dt);
            this.calibration.normPerMeter += (targetScale - this.calibration.normPerMeter) * adapt;
            this.calibration.floorY += (targetFloor - this.calibration.floorY) * adapt;
          }
        }
      } else if (!this.calibration.initialized && hipsVisible && !tooCloseToLens && torsoLen > 0.06) {
        // Temporary fallback estimate while stepping back until ankles enter frame
        this.calibration.normPerMeter = clamp(torsoLen / 0.52, 0.16, 0.78);
        this.calibration.floorY = clamp(pelvisRaw.y + torsoLen * 1.72, 0.72, 0.98);
        this.calibration.centerAx = 0;
        this.state.calibrated = false;
      }
    } else {
      // Upper-body desk mode
      if (!tooCloseToLens && shoulderWidth > 0.06 && shoulderWidth < 0.65) {
        const targetScale = clamp(shoulderWidth / 0.48, 0.16, 1.05);
        if (!this.calibration.initialized) {
          this.calibration.normPerMeter = targetScale;
          this.calibration.neutralNeckY = clamp(neckRaw.y, 0.22, 0.72);
          this.calibration.centerAx = clamp(neckRaw.ax, -0.25, 0.25);
          this.calibration.initialized = true;
          this.state.calibrated = true;
        } else {
          const adapt = 1 - Math.exp(-0.25 * dt);
          this.calibration.normPerMeter += (targetScale - this.calibration.normPerMeter) * adapt;
        }
      }
    }

    const scale = Math.max(0.16, this.calibration.normPerMeter);
    const rawPose = createNeutralPose();

    const mapFullBody = (p: { ax: number; y: number }) => ({
      x: clamp((p.ax - this.calibration.centerAx) / scale, -WALL_WIDTH * 0.47, WALL_WIDTH * 0.47),
      y: clamp(
        (this.calibration.floorY - p.y) / scale + 0.08,
        0.06,
        WALL_HEIGHT - 0.1
      ),
    });

    const mapUpperBody = (p: { ax: number; y: number }) => ({
      x: clamp((p.ax - this.calibration.centerAx) / scale, -WALL_WIDTH * 0.47, WALL_WIDTH * 0.47),
      y: clamp(
        1.48 + (this.calibration.neutralNeckY - p.y) / scale,
        0.52,
        WALL_HEIGHT - 0.1
      ),
    });

    const mapper = this.mode === 'full-body' ? mapFullBody : mapUpperBody;

    // Ignore occluded head landmarks and hold the last position when hidden.
    const headPoints = [LM.NOSE, LM.LEFT_EAR, LM.RIGHT_EAR]
      .filter((i) => visible(lms[i]))
      .map(pt);
    rawPose.head = this.smoothedPose.head;
    if (headPoints.length) {
      rawPose.head = mapper({
        ax: headPoints.reduce((sum, p) => sum + p.ax, 0) / headPoints.length,
        y: headPoints.reduce((sum, p) => sum + p.y, 0) / headPoints.length - scale * 0.05,
      });
    }
    rawPose.neck = mapper(neckRaw);
    rawPose.leftShoulder = mapper(lSh);
    rawPose.rightShoulder = mapper(rSh);
    rawPose.leftElbow = visible(lms[LM.LEFT_ELBOW]) ? mapper(lEl) : this.smoothedPose.leftElbow;
    rawPose.rightElbow = visible(lms[LM.RIGHT_ELBOW]) ? mapper(rEl) : this.smoothedPose.rightElbow;
    rawPose.leftWrist = visible(lms[LM.LEFT_WRIST]) ? mapper(lWr) : this.smoothedPose.leftWrist;
    rawPose.rightWrist = visible(lms[LM.RIGHT_WRIST]) ? mapper(rWr) : this.smoothedPose.rightWrist;

    if (this.mode === 'full-body') {
      rawPose.pelvis = mapper(pelvisRaw);
      rawPose.leftHip = mapper(lHip);
      rawPose.rightHip = mapper(rHip);

      if (lKn.vis > 0.35 && lAn.vis > 0.3) {
        rawPose.leftKnee = mapper(lKn);
        rawPose.leftAnkle = mapper(lAn);
      } else {
        // Synthesize natural leg under hip when lower legs are cropped
        rawPose.leftKnee = {
          x: rawPose.leftHip.x - 0.03,
          y: Math.max(0.32, rawPose.leftHip.y * 0.52),
        };
        rawPose.leftAnkle = { x: rawPose.leftHip.x - 0.04, y: 0.08 };
      }

      if (rKn.vis > 0.35 && rAn.vis > 0.3) {
        rawPose.rightKnee = mapper(rKn);
        rawPose.rightAnkle = mapper(rAn);
      } else {
        rawPose.rightKnee = {
          x: rawPose.rightHip.x + 0.03,
          y: Math.max(0.32, rawPose.rightHip.y * 0.52),
        };
        rawPose.rightAnkle = { x: rawPose.rightHip.x + 0.04, y: 0.08 };
      }

      if (!anklesVisible) {
        this.state.statusText = 'Step back so your legs are visible or switch to Desk Mode';
      } else {
        this.state.statusText = this.calibration.initialized
          ? 'Full-body tracking locked!'
          : 'Stand upright with both feet level';
      }
    } else {
      // Upper-body Desk Mode: keep hips/legs gracefully planted under torso!
      const swayX = clamp(rawPose.neck.x * 0.65, -0.85, 0.85);
      const duckDrop = Math.max(0, 1.48 - rawPose.neck.y);
      const pelvisY = clamp(0.98 - duckDrop * 0.72, 0.52, 1.06);

      rawPose.pelvis = { x: swayX, y: pelvisY };
      rawPose.leftHip = { x: swayX - 0.15, y: pelvisY - 0.02 };
      rawPose.rightHip = { x: swayX + 0.15, y: pelvisY - 0.02 };

      const kneeOut = 0.05 + duckDrop * 0.25;
      rawPose.leftKnee = {
        x: swayX - 0.18 - kneeOut,
        y: clamp(pelvisY * 0.52, 0.28, 0.56),
      };
      rawPose.rightKnee = {
        x: swayX + 0.18 + kneeOut,
        y: clamp(pelvisY * 0.52, 0.28, 0.56),
      };
      rawPose.leftAnkle = { x: swayX - 0.20, y: 0.08 };
      rawPose.rightAnkle = { x: swayX + 0.20, y: 0.08 };

      this.state.statusText = this.calibration.initialized ? 'Upper-body desk tracking locked!' : 'Step back to show both shoulders';
    }

    // Adaptive velocity-aware exponential smoothing with NaN guard
    for (const k of Object.keys(rawPose) as JointName[]) {
      const curr = this.smoothedPose[k];
      const next = rawPose[k];
      if (!Number.isFinite(next.x) || !Number.isFinite(next.y)) continue;
      if (!Number.isFinite(curr.x) || !Number.isFinite(curr.y)) {
        curr.x = next.x;
        curr.y = next.y;
        continue;
      }
      const dist = Math.hypot(next.x - curr.x, next.y - curr.y);
      const speed = dist / Math.max(dt, 0.008);
      // Higher cutoff when moving rapidly, lower cutoff when holding still
      const cutoff = 7.5 + Math.min(24, speed * 9.0);
      const alpha = 1 - Math.exp(-cutoff * Math.max(dt, 0.008));
      curr.x += (next.x - curr.x) * alpha;
      curr.y += (next.y - curr.y) * alpha;
    }
  }
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}
