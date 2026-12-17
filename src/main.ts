import { PoseTracker } from './poseTracker';
import { getTemplatesForMode, pickNextTemplate } from './poseLibrary';
import { SoundFx } from './soundFx';
import { StudioScene } from './studioScene';
import {
  type BodyPartGroup,
  type Difficulty,
  type FitEvaluation,
  type InputSource,
  type PoseTemplate,
  type TrackingMode,
  createNeutralPose,
} from './types';
import { type BuiltWall, buildWall } from './wallBuilder';

type GamePhase = 'menu' | 'countdown' | 'approaching' | 'pass_clear' | 'fail_knock' | 'gameover';

const BEST_SCORE_KEY = 'kabe_pose_best_score_v1';

// MediaPipe 33-landmark pairs to draw on PiP skeleton canvas
const SKELETON_EDGES: Array<[number, number]> = [
  [11, 12],
  [11, 13],
  [13, 15],
  [12, 14],
  [14, 16],
  [11, 23],
  [12, 24],
  [23, 24],
  [23, 25],
  [25, 27],
  [24, 26],
  [26, 28],
];

class WallGameApp {
  private readonly studio: StudioScene;
  private readonly tracker = new PoseTracker();
  private readonly sfx = new SoundFx();

  // DOM Elements
  private readonly videoEl = document.getElementById('webcam-video') as HTMLVideoElement;
  private readonly skelCanvas = document.getElementById('skeleton-canvas') as HTMLCanvasElement;
  private readonly skelCtx = this.skelCanvas.getContext('2d')!;
  private readonly pipPanel = document.getElementById('pip-panel')!;
  private readonly pipPlaceholder = document.getElementById('pip-placeholder')!;
  private readonly pipDot = document.getElementById('pip-dot')!;
  private readonly pipStatus = document.getElementById('pip-status')!;

  private readonly hudTop = document.getElementById('hud-top')!;
  private readonly hudScore = document.getElementById('hud-score')!;
  private readonly hudCombo = document.getElementById('hud-combo')!;
  private readonly hudWave = document.getElementById('hud-wave')!;
  private readonly hudPoseJp = document.getElementById('hud-pose-jp')!;
  private readonly hudPoseEn = document.getElementById('hud-pose-en')!;
  private readonly hudPoseHint = document.getElementById('hud-pose-hint')!;
  private readonly hudFitBar = document.getElementById('hud-fit-bar')!;
  private readonly hudFitPct = document.getElementById('hud-fit-pct')!;
  private readonly hudLives = document.getElementById('hud-lives')!;
  private readonly partChips = Array.from(
    document.querySelectorAll<HTMLElement>('#hud-part-chips .part-chip')
  );

  private readonly centerStamp = document.getElementById('center-stamp')!;
  private readonly stampJp = document.getElementById('stamp-jp')!;
  private readonly stampMain = document.getElementById('stamp-main')!;
  private readonly stampSub = document.getElementById('stamp-sub')!;

  private readonly setupOverlay = document.getElementById('setup-overlay')!;
  private readonly setupTrackerMsg = document.getElementById('setup-tracker-msg')!;
  private readonly setupBestScore = document.getElementById('setup-best-score')!;
  private readonly cameraCtaRow = document.getElementById('camera-cta-row')!;
  private readonly modeDesc = document.getElementById('mode-desc')!;

  private readonly demoPanel = document.getElementById('demo-panel')!;
  private readonly demoButtonsWrap = document.getElementById('demo-pose-buttons')!;

  private readonly gameoverOverlay = document.getElementById('gameover-overlay')!;
  private readonly goScore = document.getElementById('go-score')!;
  private readonly goCleared = document.getElementById('go-cleared')!;
  private readonly goCombo = document.getElementById('go-combo')!;
  private readonly goBest = document.getElementById('go-best')!;

  private readonly btnEnableCamera = document.getElementById('btn-enable-camera') as HTMLButtonElement;
  private readonly btnCamHud = document.getElementById('btn-cam-hud') as HTMLButtonElement;
  private readonly btnStartGame = document.getElementById('btn-start-game') as HTMLButtonElement;
  private readonly btnMute = document.getElementById('btn-mute') as HTMLButtonElement;

  private readonly handsUpSetup = document.getElementById('hands-up-setup')!;
  private readonly handsUpSetupFill = document.getElementById('hands-up-setup-fill')!;
  private readonly handsUpSetupText = document.getElementById('hands-up-setup-text')!;
  private readonly handsUpGo = document.getElementById('hands-up-go')!;
  private readonly handsUpGoFill = document.getElementById('hands-up-go-fill')!;
  private readonly handsUpGoText = document.getElementById('hands-up-go-text')!;

  private handsUpHoldSec = 0;
  private handsUpCooldown = 0;

  // Game State
  private phase: GamePhase = 'menu';
  private difficulty: Difficulty = 'normal';
  private score = 0;
  private bestScore = 0;
  private combo = 0;
  private maxCombo = 0;
  private lives = 3;
  private wave = 0;
  private clearedCount = 0;

  private activeWall: BuiltWall | null = null;
  private lastTemplateId: string | null = null;
  private wallZ = -23.5;
  private wallSpeed = 3.6;
  private phaseTimer = 0;
  private lastCountdownStep = -1;
  private recentPassGrace = 0;
  private wasPassing = false;
  private lastFrameMs = performance.now();
  private splashPlayed = false;

  constructor() {
    const stageContainer = document.getElementById('stage-container')!;
    this.studio = new StudioScene(stageContainer);

    this.bestScore = Number(localStorage.getItem(BEST_SCORE_KEY) || '0') || 0;
    this.setupBestScore.textContent = String(this.bestScore);

    this.bindUI();
    this.rebuildDemoButtons();
    this.syncSetupVisibility();

    requestAnimationFrame(this.loop);
  }

  private bindUI(): void {
    // Input source toggle (Webcam vs Demo)
    document.querySelectorAll<HTMLButtonElement>('#input-toggle .seg-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const src = btn.dataset.source as InputSource;
        this.setInputSource(src);
      });
    });

    // Body framing mode toggle (Full Body vs Upper Body)
    document.querySelectorAll<HTMLButtonElement>('#mode-toggle .seg-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        const mode = btn.dataset.mode as TrackingMode;
        this.setTrackingMode(mode);
      });
    });

    // Difficulty toggle
    document.querySelectorAll<HTMLButtonElement>('#diff-toggle .seg-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.difficulty = btn.dataset.diff as Difficulty;
        document.querySelectorAll('#diff-toggle .seg-btn').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
      });
    });

    this.btnEnableCamera.addEventListener('click', () => {
      void this.toggleWebcam();
    });

    this.btnCamHud.addEventListener('click', () => {
      void this.toggleWebcam();
    });

    this.btnStartGame.addEventListener('click', async () => {
      await this.startMatch();
    });

    document.getElementById('btn-play-again')!.addEventListener('click', async () => {
      await this.startMatch();
    });

    document.getElementById('btn-back-setup')!.addEventListener('click', () => {
      this.returnToMenu();
    });

    document.getElementById('btn-menu')!.addEventListener('click', () => {
      this.returnToMenu();
    });

    const recalibrate = () => {
      this.tracker.resetCalibration();
      this.showTransientStamp('CALIBRATING', 'キャリブレーション', 'Stand naturally for 1 sec', 'count', 1.1);
    };
    document.getElementById('btn-recalibrate-hud')!.addEventListener('click', recalibrate);
    document.getElementById('btn-recalibrate-pip')!.addEventListener('click', recalibrate);

    const btnGhost = document.getElementById('btn-ghost-toggle') as HTMLButtonElement;
    btnGhost.addEventListener('click', () => {
      const ghost = this.studio.toggleGhostAvatar();
      btnGhost.textContent = ghost ? '👻' : '🤖';
      btnGhost.title = ghost ? 'Avatar: See-Through (click for Solid)' : 'Avatar: Solid (click for See-Through)';
    });

    this.btnMute.addEventListener('click', () => {
      const muted = this.sfx.toggleMute();
      this.btnMute.textContent = muted ? '🔇' : '🔊';
    });

    // Keyboard shortcuts (Demo Puppeteer & Quick Controls)
    window.addEventListener('keydown', (e) => {
      if (e.code === 'Space' && this.phase === 'menu') {
        e.preventDefault();
        void this.startMatch();
        return;
      }
      if (this.tracker.getSource() !== 'demo') return;

      const templates = getTemplatesForMode(this.tracker.getMode());
      if (e.key >= '1' && e.key <= '9') {
        const idx = Number(e.key) - 1;
        if (templates[idx]) {
          this.tracker.setDemoPose(templates[idx].pose);
        }
      } else if (e.key === '0') {
        this.tracker.setDemoPose(createNeutralPose());
      } else if (e.key.toLowerCase() === 'm' && this.activeWall) {
        this.tracker.setDemoPose(this.activeWall.template.pose);
      } else if (e.key === 'ArrowLeft') {
        this.tracker.shiftDemoOffset(-0.14, 0);
      } else if (e.key === 'ArrowRight') {
        this.tracker.shiftDemoOffset(0.14, 0);
      } else if (e.key === 'ArrowDown') {
        this.tracker.shiftDemoOffset(0, -0.12);
      } else if (e.key === 'ArrowUp') {
        this.tracker.shiftDemoOffset(0, 0.12);
      }
    });
  }

  private setInputSource(source: InputSource): void {
    this.tracker.setSource(source);
    document.querySelectorAll<HTMLButtonElement>('#input-toggle .seg-btn').forEach((b) => {
      b.classList.toggle('active', b.dataset.source === source);
    });
    if (source === 'demo') {
      this.tracker.stopWebcam();
      this.tracker.setDemoPose(createNeutralPose());
    }
    this.syncSetupVisibility();
    this.syncCameraButtons();
  }

  private setTrackingMode(mode: TrackingMode): void {
    this.tracker.setMode(mode);
    document.querySelectorAll<HTMLButtonElement>('#mode-toggle .seg-btn').forEach((b) => {
      b.classList.toggle('active', b.dataset.mode === mode);
    });
    this.modeDesc.textContent =
      mode === 'full-body'
        ? 'Stand 2–3m from webcam so head to feet are visible. Includes squats, sumo & crane poses!'
        : 'Play right from your desk! Tracks your head, torso lean, and arms while keeping legs planted.';
    this.rebuildDemoButtons();
    this.syncPartChipVisibility();
  }

  private syncPartChipVisibility(): void {
    const isUpper = this.tracker.getMode() === 'upper-body';
    for (const chip of this.partChips) {
      const part = chip.dataset.part as BodyPartGroup;
      if (part === 'leftLeg' || part === 'rightLeg') {
        chip.classList.toggle('hidden', isUpper);
      }
    }
  }

  private syncSetupVisibility(): void {
    const isDemo = this.tracker.getSource() === 'demo';
    this.cameraCtaRow.classList.toggle('hidden', isDemo);
    this.pipPanel.classList.toggle('hidden', isDemo);
    this.demoPanel.classList.toggle('hidden', !isDemo);
    this.syncPartChipVisibility();
  }

  private rebuildDemoButtons(): void {
    this.demoButtonsWrap.innerHTML = '';

    const matchBtn = document.createElement('button');
    matchBtn.className = 'demo-pose-btn match-btn';
    matchBtn.textContent = '✨ Match Wall [M]';
    matchBtn.addEventListener('click', () => {
      if (this.activeWall) {
        this.tracker.setDemoPose(this.activeWall.template.pose);
      }
    });
    this.demoButtonsWrap.appendChild(matchBtn);

    const neutralBtn = document.createElement('button');
    neutralBtn.className = 'demo-pose-btn';
    neutralBtn.textContent = '0: Neutral';
    neutralBtn.addEventListener('click', () => {
      this.tracker.setDemoPose(createNeutralPose());
    });
    this.demoButtonsWrap.appendChild(neutralBtn);

    const templates = getTemplatesForMode(this.tracker.getMode());
    templates.slice(0, 9).forEach((tpl, i) => {
      const btn = document.createElement('button');
      btn.className = 'demo-pose-btn';
      btn.textContent = `${i + 1}: ${tpl.name}`;
      btn.addEventListener('click', () => {
        this.tracker.setDemoPose(tpl.pose);
      });
      this.demoButtonsWrap.appendChild(btn);
    });
  }

  private syncCameraButtons(): void {
    const camOn = this.tracker.getState().cameraActive;
    this.btnEnableCamera.textContent = camOn ? '🟢 Camera ON (Turn Off)' : '📷 Enable Webcam & Test Pose';
    this.btnEnableCamera.classList.toggle('hw-on', camOn);
    this.btnCamHud.classList.toggle('hw-on', camOn);
    this.btnCamHud.classList.toggle('hw-off', !camOn);
    this.btnCamHud.title = camOn ? 'Camera ON — Click to Turn Off' : 'Camera OFF — Click to Turn On';
    this.pipPlaceholder.classList.toggle('hidden', camOn);

    const showHandsUp = camOn && this.tracker.getSource() === 'webcam';
    this.handsUpSetup.classList.toggle('hidden', !showHandsUp);
    this.handsUpGo.classList.toggle('hidden', !showHandsUp);
  }

  private async toggleWebcam(): Promise<void> {
    if (this.tracker.getState().cameraActive) {
      this.tracker.stopWebcam();
      this.syncCameraButtons();
      this.setupTrackerMsg.textContent = 'Camera turned off. Re-enable anytime or switch to Demo / Keys.';
      return;
    }
    await this.activateWebcam();
  }

  private async activateWebcam(): Promise<boolean> {
    this.btnEnableCamera.disabled = true;
    this.btnEnableCamera.textContent = 'Starting Camera...';
    this.setupTrackerMsg.textContent = 'Requesting camera & loading Pose AI...';

    const ok = await this.tracker.startWebcam(this.videoEl);
    this.btnEnableCamera.disabled = false;
    this.syncCameraButtons();

    if (ok) {
      this.setupTrackerMsg.textContent = 'Live! Step back & raise BOTH hands overhead to start hands-free!';
      return true;
    } else {
      const err = this.tracker.getState().error || 'Could not access webcam.';
      this.setupTrackerMsg.textContent = `${err} (Or switch to Demo / Keys mode!)`;
      return false;
    }
  }

  private async startMatch(): Promise<void> {
    if (this.tracker.getSource() === 'webcam' && !this.tracker.getState().cameraActive) {
      const ok = await this.activateWebcam();
      if (!ok) return;
    }

    this.score = 0;
    this.combo = 0;
    this.maxCombo = 0;
    this.lives = 3;
    this.wave = 0;
    this.clearedCount = 0;
    this.lastTemplateId = null;

    this.studio.resetAvatar();
    this.studio.setWall(null);
    this.activeWall = null;

    this.setupOverlay.classList.add('hidden');
    this.gameoverOverlay.classList.add('hidden');
    this.hudTop.classList.remove('hidden');
    this.syncSetupVisibility();
    this.updateScoreHud();

    // Reset top wall banner during countdown so it doesn't show stale pose text
    this.hudPoseJp.textContent = 'じゅんび！';
    this.hudPoseEn.textContent = 'GET READY!';
    this.hudPoseHint.textContent = 'Watch the tunnel — strike the oncoming wall pose!';
    this.hudFitBar.style.width = '0%';
    this.hudFitPct.textContent = '--';
    this.hudFitPct.style.color = 'var(--muted)';
    for (const chip of this.partChips) {
      chip.classList.remove('clear', 'warning', 'hit');
    }

    // Give extra time to walk back from the keyboard in Webcam Full-Body mode!
    const needsStepBack =
      this.tracker.getSource() === 'webcam' && this.tracker.getMode() === 'full-body';
    this.tracker.resetCalibration();

    // Begin countdown
    this.phase = 'countdown';
    this.phaseTimer = needsStepBack ? 4.5 : 2.7;
    this.lastCountdownStep = -1;
  }

  private returnToMenu(): void {
    this.phase = 'menu';
    this.activeWall = null;
    this.studio.setWall(null);
    this.studio.resetAvatar();
    this.hudTop.classList.add('hidden');
    this.gameoverOverlay.classList.add('hidden');
    this.centerStamp.classList.add('hidden');
    this.setupOverlay.classList.remove('hidden');
    this.setupBestScore.textContent = String(this.bestScore);
    this.syncSetupVisibility();
  }

  private spawnNextWall(): void {
    this.wave += 1;
    const mode = this.tracker.getMode();
    const tpl: PoseTemplate = pickNextTemplate(mode, this.wave, this.lastTemplateId);
    this.lastTemplateId = tpl.id;

    const wall = buildWall(tpl, mode, this.difficulty);
    this.activeWall = wall;
    this.studio.setWall(wall);
    this.studio.resetAvatar();

    this.wallZ = -23.5;
    this.studio.setWallZ(this.wallZ);

    const baseSpeed = this.difficulty === 'easy' ? 3.05 : this.difficulty === 'hard' ? 4.35 : 3.65;
    this.wallSpeed = Math.min(baseSpeed + (this.wave - 1) * 0.2, baseSpeed + 2.4);

    this.hudWave.textContent = `#${this.wave}`;
    this.hudPoseJp.textContent = tpl.jpName;
    this.hudPoseEn.textContent = tpl.name;
    this.hudPoseHint.textContent = tpl.hint;

    this.recentPassGrace = 0;
    this.wasPassing = false;
    this.splashPlayed = false;
    this.phase = 'approaching';
    this.sfx.playWallLaunch();
  }

  private updateScoreHud(): void {
    this.hudScore.textContent = String(this.score);
    this.hudWave.textContent = `#${Math.max(1, this.wave)}`;
    this.hudLives.textContent = '❤️'.repeat(Math.max(0, this.lives)) + '🖤'.repeat(Math.max(0, 3 - this.lives));

    if (this.combo >= 2) {
      this.hudCombo.classList.remove('hidden');
      this.hudCombo.querySelector('.value')!.textContent = `x${this.combo} COMBO!`;
    } else {
      this.hudCombo.classList.add('hidden');
    }
  }

  private updateFitHud(fit: FitEvaluation): void {
    this.hudFitBar.style.width = `${fit.overallScore}%`;
    this.hudFitPct.textContent = fit.passing ? `${fit.overallScore}% ✓` : `${fit.overallScore}%`;
    this.hudFitPct.style.color = fit.passing
      ? 'var(--green)'
      : fit.overallScore >= 65
        ? 'var(--gold)'
        : 'var(--red)';

    for (const chip of this.partChips) {
      const part = chip.dataset.part as BodyPartGroup;
      const st = fit.parts[part].status;
      chip.classList.remove('clear', 'warning', 'hit');
      chip.classList.add(st);
    }
  }

  private showStamp(
    main: string,
    jp: string,
    sub: string,
    kind: 'pass' | 'fail' | 'count'
  ): void {
    this.centerStamp.classList.remove('hidden', 'pass', 'fail', 'count');
    this.centerStamp.classList.add(kind);
    // Restart pop animation
    void this.centerStamp.offsetWidth;
    this.stampJp.textContent = jp;
    this.stampMain.textContent = main;
    this.stampSub.textContent = sub;
  }

  private stampHideTimeout: number | null = null;
  private showTransientStamp(
    main: string,
    jp: string,
    sub: string,
    kind: 'pass' | 'fail' | 'count',
    seconds: number
  ): void {
    if (this.stampHideTimeout !== null) {
      window.clearTimeout(this.stampHideTimeout);
    }
    this.showStamp(main, jp, sub, kind);
    this.stampHideTimeout = window.setTimeout(() => {
      if (this.phase === 'approaching' || this.phase === 'menu') {
        this.centerStamp.classList.add('hidden');
      }
      this.stampHideTimeout = null;
    }, seconds * 1000);
  }

  private drawSkeletonPiP(
    landmarks: Array<{ x: number; y: number; visibility: number }> | null,
    fit: FitEvaluation | null
  ): void {
    const w = this.skelCanvas.width;
    const h = this.skelCanvas.height;
    this.skelCtx.clearRect(0, 0, w, h);
    if (!landmarks) return;

    const strokeColor = fit
      ? fit.passing
        ? '#00f5a0'
        : fit.overallScore >= 65
          ? '#ffbe0b'
          : '#ff2458'
      : '#00e5ff';

    this.skelCtx.lineWidth = 3;
    this.skelCtx.lineCap = 'round';
    this.skelCtx.strokeStyle = strokeColor;

    for (const [aIdx, bIdx] of SKELETON_EDGES) {
      const a = landmarks[aIdx];
      const b = landmarks[bIdx];
      if (!a || !b || a.visibility < 0.3 || b.visibility < 0.3) continue;
      this.skelCtx.beginPath();
      this.skelCtx.moveTo(a.x * w, a.y * h);
      this.skelCtx.lineTo(b.x * w, b.y * h);
      this.skelCtx.stroke();
    }

    // Draw joint dots
    for (const idx of [0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]) {
      const p = landmarks[idx];
      if (!p || p.visibility < 0.3) continue;
      this.skelCtx.fillStyle = idx === 15 || idx === 16 ? '#ffbe0b' : '#ffffff';
      this.skelCtx.beginPath();
      this.skelCtx.arc(p.x * w, p.y * h, idx === 0 ? 5 : 3.5, 0, Math.PI * 2);
      this.skelCtx.fill();
    }
  }

  private loop = (nowMs: number): void => {
    // Schedule next frame FIRST so a transient error can never freeze the game loop!
    requestAnimationFrame(this.loop);

    try {
      const dt = Math.min(0.05, Math.max(0.001, (nowMs - this.lastFrameMs) / 1000));
      this.lastFrameMs = nowMs;

      const trackerState = this.tracker.update(dt, nowMs);

      // Update PiP webcam indicators
      if (trackerState.source === 'webcam') {
        this.pipStatus.textContent = trackerState.statusText;
        this.pipDot.classList.toggle('live', trackerState.personDetected);
        this.pipDot.classList.toggle('warn', trackerState.cameraActive && !trackerState.personDetected);
      }

      // Hands-free body gesture: raise BOTH hands overhead on Menu or Game Over to start/restart!
      this.handsUpCooldown = Math.max(0, this.handsUpCooldown - dt);
      if (
        (this.phase === 'menu' || this.phase === 'gameover') &&
        trackerState.source === 'webcam' &&
        trackerState.cameraActive &&
        this.handsUpCooldown <= 0
      ) {
        const p = trackerState.pose;
        const points = trackerState.rawMirroredLandmarks;
        const bothHandsHigh = points && [15, 16].every((i) => {
          const wrist = points[i];
          return wrist.visibility >= 0.4 && wrist.x >= 0 && wrist.x <= 1 && wrist.y >= 0 && wrist.y <= 1;
        }) && p.leftWrist.y > p.head.y - 0.04 && p.rightWrist.y > p.head.y - 0.04;
        if (bothHandsHigh) {
          this.handsUpHoldSec = Math.min(1.25, this.handsUpHoldSec + dt);
        } else {
          this.handsUpHoldSec = Math.max(0, this.handsUpHoldSec - dt * 2.2);
        }
        const pct = Math.round((this.handsUpHoldSec / 1.25) * 100);
        this.handsUpSetupFill.style.width = `${pct}%`;
        this.handsUpGoFill.style.width = `${pct}%`;
        this.handsUpSetupText.textContent =
          pct > 5
            ? `🙌 HOLD HANDS UP TO START... ${pct}%`
            : '🙌 Hands-free: Raise BOTH hands overhead to start!';
        this.handsUpGoText.textContent =
          pct > 5
            ? `🙌 HOLD HANDS UP FOR REMATCH... ${pct}%`
            : '🙌 Raise BOTH hands overhead for instant rematch!';

        if (this.handsUpHoldSec >= 1.25) {
          this.handsUpHoldSec = 0;
          this.handsUpCooldown = 2.0;
          this.handsUpSetupFill.style.width = '0%';
          this.handsUpGoFill.style.width = '0%';
          void this.startMatch();
        }
      } else {
        this.handsUpHoldSec = 0;
        this.handsUpSetupFill.style.width = '0%';
        this.handsUpGoFill.style.width = '0%';
      }

      let currentFit: FitEvaluation | null = null;

      if (this.phase === 'countdown') {
        this.phaseTimer -= dt;
        const step = Math.ceil(this.phaseTimer);
        if (step !== this.lastCountdownStep && step >= 1) {
          this.lastCountdownStep = step;
          const isStepBack = step >= 4;
          const sub = isStepBack
            ? 'Step back into full view!'
            : 'Get ready to strike the pose!';
          // Fresh calibration once the player has walked back to their play spot
          if (step === 1 && trackerState.source === 'webcam') {
            this.tracker.resetCalibration();
          }
          this.showStamp(String(step), isStepBack ? 'さがって！' : 'じゅんび！', sub, 'count');
          this.sfx.playCountdown(false);
        }
        if (this.phaseTimer <= 0) {
          this.sfx.playCountdown(true);
          this.centerStamp.classList.add('hidden');
          this.spawnNextWall();
        }
      } else if (this.phase === 'approaching' && this.activeWall) {
        this.wallZ += this.wallSpeed * dt;
        this.studio.setWallZ(this.wallZ);

        currentFit = this.activeWall.evaluateFit(trackerState.pose);
        const proximity = Math.max(0, Math.min(1, (this.wallZ + 23.5) / 23.5));
        this.activeWall.updatePlayerProjection(trackerState.pose, currentFit, proximity);
        this.updateFitHud(currentFit);

        if (currentFit.passing) {
          this.recentPassGrace = 0.2;
          if (!this.wasPassing) {
            this.sfx.playFitLock();
          }
          this.wasPassing = true;
        } else {
          this.recentPassGrace = Math.max(0, this.recentPassGrace - dt);
          this.wasPassing = false;
        }

        // Check collision right as the foam wall crosses the contestant at z = 0
        if (this.wallZ >= -0.16) {
          const passed = currentFit.passing || this.recentPassGrace > 0;
          if (passed) {
            this.combo += 1;
            this.maxCombo = Math.max(this.maxCombo, this.combo);
            this.clearedCount += 1;
            const pts = Math.round((100 + currentFit.overallScore) * (1 + (this.combo - 1) * 0.25));
            this.score += pts;
            if (this.score > this.bestScore) {
              this.bestScore = this.score;
              localStorage.setItem(BEST_SCORE_KEY, String(this.bestScore));
            }
            this.updateScoreHud();
            this.studio.triggerPassEffect();
            this.sfx.playPass(this.combo);
            this.showStamp(
              'CLEAR!',
              this.combo >= 3 ? 'スゴい！パーフェクト！' : 'クリア！',
              `+${pts} PTS${this.combo >= 2 ? `  •  x${this.combo} STREAK!` : ''}`,
              'pass'
            );
            this.phase = 'pass_clear';
            this.phaseTimer = 1.35;
          } else {
            this.combo = 0;
            this.lives -= 1;
            this.updateScoreHud();
            this.studio.triggerFailEffect();
            this.sfx.playFail();
            this.showStamp(
              'OUT!!',
              'ざんねん！ドボン！',
              this.lives > 0 ? `${this.lives} ${this.lives === 1 ? 'LIFE' : 'LIVES'} LEFT!` : 'INTO THE POOL!',
              'fail'
            );
            this.phase = 'fail_knock';
            this.phaseTimer = 2.05;
          }
        }
      } else if (this.phase === 'pass_clear') {
        // Wall glides cleanly past the player
        this.wallZ += this.wallSpeed * 1.45 * dt;
        this.studio.setWallZ(this.wallZ);
        this.phaseTimer -= dt;
        if (this.phaseTimer <= 0) {
          this.centerStamp.classList.add('hidden');
          this.spawnNextWall();
        }
      } else if (this.phase === 'fail_knock') {
        // Wall gently pushes forward a little after impact then stops
        if (this.wallZ < 0.65) {
          this.wallZ += this.wallSpeed * 0.45 * dt;
          this.studio.setWallZ(this.wallZ);
        }
        this.phaseTimer -= dt;
        if (!this.splashPlayed && this.phaseTimer < 1.52) {
          this.splashPlayed = true;
          this.sfx.playSplash();
        }
        if (this.phaseTimer <= 0) {
          this.centerStamp.classList.add('hidden');
          if (this.lives <= 0) {
            this.triggerGameOver();
          } else {
            this.spawnNextWall();
          }
        }
      }

      this.drawSkeletonPiP(trackerState.rawMirroredLandmarks, currentFit);
      this.studio.update(dt, trackerState.pose, currentFit);
    } catch (err) {
      console.error('Frame error recovered:', err);
    }
  };

  private triggerGameOver(): void {
    this.phase = 'gameover';
    this.sfx.playGameOver();
    this.hudTop.classList.add('hidden');
    this.goScore.textContent = String(this.score);
    this.goCleared.textContent = String(this.clearedCount);
    this.goCombo.textContent = `x${this.maxCombo}`;
    this.goBest.textContent = String(this.bestScore);
    this.gameoverOverlay.classList.remove('hidden');
  }
}

new WallGameApp();
