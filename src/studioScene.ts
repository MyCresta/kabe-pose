import * as THREE from 'three';
import {
  BODY_SEGMENTS,
  type BodyPartGroup,
  type BodyPose,
  type FitEvaluation,
  HEAD_RADIUS,
  WALL_HEIGHT,
  WALL_WIDTH,
} from './types';
import { type BuiltWall } from './wallBuilder';

interface Particle {
  mesh: THREE.Mesh;
  vel: THREE.Vector3;
  rotVel: THREE.Vector3;
  life: number;
  maxLife: number;
  gravity: number;
}

class ContestantAvatar {
  public readonly root = new THREE.Group();
  private readonly bodyGroup = new THREE.Group();

  private readonly limbMeshes: Array<{
    mesh: THREE.Mesh;
    a: keyof BodyPose;
    b: keyof BodyPose;
    radius: number;
    part: BodyPartGroup;
    mat: THREE.MeshStandardMaterial;
  }> = [];

  private readonly jointSpheres = new Map<
    keyof BodyPose,
    { mesh: THREE.Mesh; part: BodyPartGroup; mat: THREE.MeshStandardMaterial }
  >();

  private readonly headGroup = new THREE.Group();
  private readonly headMat: THREE.MeshStandardMaterial;
  private readonly visorMat: THREE.MeshStandardMaterial;
  private readonly badgeMat: THREE.MeshBasicMaterial;
  private readonly chestBadge: THREE.Mesh;
  private ghostMode = true;

  private knockState: 'idle' | 'knocked' | 'celebrate' = 'idle';
  private animTimer = 0;
  private knockVel = new THREE.Vector3();
  private knockRot = new THREE.Vector3();

  constructor() {
    this.root.add(this.bodyGroup);

    const makeSuitMat = (opacity: number) =>
      new THREE.MeshStandardMaterial({
        color: 0xdce7f7,
        metalness: 0.72,
        roughness: 0.24,
        emissive: new THREE.Color(0x000000),
        emissiveIntensity: 0.0,
        transparent: true,
        opacity,
        depthWrite: false,
      });

    this.headMat = makeSuitMat(0.42);

    // Helmet + glossy dark visor + studio antenna/stripe
    const helmet = new THREE.Mesh(
      new THREE.SphereGeometry(HEAD_RADIUS, 24, 20),
      this.headMat
    );
    helmet.castShadow = true;
    this.headGroup.add(helmet);

    // Visor faces -Z (looking toward the oncoming wall!)
    this.visorMat = new THREE.MeshStandardMaterial({
      color: 0x0b132b,
      metalness: 0.9,
      roughness: 0.1,
      emissive: 0x00a8e8,
      emissiveIntensity: 0.35,
      transparent: true,
      opacity: 0.55,
      depthWrite: false,
    });
    const visor = new THREE.Mesh(
      new THREE.SphereGeometry(HEAD_RADIUS * 0.9, 18, 14, -Math.PI * 0.35, Math.PI * 0.7, Math.PI * 0.26, Math.PI * 0.36),
      this.visorMat
    );
    visor.rotation.y = Math.PI; // face -Z
    visor.position.z = -0.025;
    this.headGroup.add(visor);

    // Neon headband stripe visible from the rear TV camera (+Z)!
    const stripeMat = new THREE.MeshStandardMaterial({
      color: 0xff2e93,
      emissive: 0xff2e93,
      emissiveIntensity: 0.65,
      roughness: 0.3,
      transparent: true,
      opacity: 0.85,
    });
    const band = new THREE.Mesh(
      new THREE.TorusGeometry(HEAD_RADIUS * 0.96, 0.018, 10, 24),
      stripeMat
    );
    band.rotation.x = Math.PI / 2;
    band.position.y = 0.03;
    this.headGroup.add(band);

    this.bodyGroup.add(this.headGroup);

    // Limb cylinders (translucent so oncoming wall cutout stays crystal clear!)
    const unitCyl = new THREE.CylinderGeometry(1, 1, 1, 16);
    for (const seg of BODY_SEGMENTS) {
      const baseOp = seg.part === 'torso' ? 0.34 : 0.52;
      const mat = makeSuitMat(baseOp);
      const mesh = new THREE.Mesh(unitCyl, mat);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      mesh.renderOrder = 2;
      this.bodyGroup.add(mesh);
      this.limbMeshes.push({
        mesh,
        a: seg.a,
        b: seg.b,
        radius: seg.radius,
        part: seg.part,
        mat,
      });
    }

    // Joint spheres (shoulders, elbows, wrists, hips, knees, ankles)
    const jointDefs: Array<[keyof BodyPose, number, BodyPartGroup, boolean]> = [
      ['neck', 0.11, 'torso', false],
      ['pelvis', 0.15, 'torso', false],
      ['leftShoulder', 0.095, 'leftArm', false],
      ['rightShoulder', 0.095, 'rightArm', false],
      ['leftElbow', 0.072, 'leftArm', false],
      ['rightElbow', 0.072, 'rightArm', false],
      ['leftWrist', 0.078, 'leftArm', true],
      ['rightWrist', 0.078, 'rightArm', true],
      ['leftHip', 0.105, 'leftLeg', false],
      ['rightHip', 0.105, 'rightLeg', false],
      ['leftKnee', 0.088, 'leftLeg', false],
      ['rightKnee', 0.088, 'rightLeg', false],
      ['leftAnkle', 0.092, 'leftLeg', true],
      ['rightAnkle', 0.092, 'rightLeg', true],
    ];

    for (const [name, radius, part, isAccent] of jointDefs) {
      const baseOp = isAccent ? 0.85 : part === 'torso' ? 0.34 : 0.54;
      const mat = makeSuitMat(baseOp);
      if (isAccent) {
        // High-contrast gloves & boots so hands/feet read clearly against the wall!
        mat.color.setHex(part.includes('Arm') ? 0x00e5ff : 0xffbe0b);
        mat.metalness = 0.45;
        mat.roughness = 0.28;
        mat.depthWrite = true;
      }
      const sphere = new THREE.Mesh(new THREE.SphereGeometry(radius, 16, 14), mat);
      sphere.castShadow = true;
      sphere.renderOrder = isAccent ? 3 : 2;
      this.bodyGroup.add(sphere);
      this.jointSpheres.set(name, { mesh: sphere, part, mat });
    }

    // Back number / contestant badge facing the camera (+Z)
    const badgeCanvas = document.createElement('canvas');
    badgeCanvas.width = 128;
    badgeCanvas.height = 128;
    const bctx = badgeCanvas.getContext('2d')!;
    bctx.fillStyle = '#0f172a';
    bctx.beginPath();
    bctx.roundRect(8, 8, 112, 112, 18);
    bctx.fill();
    bctx.strokeStyle = '#00e5ff';
    bctx.lineWidth = 6;
    bctx.stroke();
    bctx.fillStyle = '#ffffff';
    bctx.font = '900 54px "Segoe UI", sans-serif';
    bctx.textAlign = 'center';
    bctx.textBaseline = 'middle';
    bctx.fillText('01', 64, 68);

    const badgeTex = new THREE.CanvasTexture(badgeCanvas);
    badgeTex.colorSpace = THREE.SRGBColorSpace;
    this.badgeMat = new THREE.MeshBasicMaterial({
      map: badgeTex,
      transparent: true,
      opacity: 0.45,
      depthWrite: false,
    });
    this.chestBadge = new THREE.Mesh(
      new THREE.PlaneGeometry(0.24, 0.24),
      this.badgeMat
    );
    this.chestBadge.renderOrder = 3;
    this.bodyGroup.add(this.chestBadge);
  }

  public setGhostMode(enabled: boolean): void {
    this.ghostMode = enabled;
    this.headMat.transparent = enabled;
    this.headMat.opacity = enabled ? 0.42 : 1.0;
    this.headMat.depthWrite = !enabled;

    this.visorMat.transparent = enabled;
    this.visorMat.opacity = enabled ? 0.55 : 1.0;
    this.visorMat.depthWrite = !enabled;

    this.badgeMat.opacity = enabled ? 0.45 : 1.0;
    this.badgeMat.depthWrite = !enabled;

    for (const limb of this.limbMeshes) {
      limb.mat.transparent = enabled;
      limb.mat.opacity = enabled ? (limb.part === 'torso' ? 0.34 : 0.52) : 1.0;
      limb.mat.depthWrite = !enabled;
    }

    for (const [name, entry] of this.jointSpheres.entries()) {
      const isAccent =
        name === 'leftWrist' || name === 'rightWrist' || name === 'leftAnkle' || name === 'rightAnkle';
      entry.mat.transparent = enabled;
      entry.mat.opacity = enabled ? (isAccent ? 0.85 : entry.part === 'torso' ? 0.34 : 0.54) : 1.0;
      entry.mat.depthWrite = !enabled || isAccent;
    }
  }

  public isGhostMode(): boolean {
    return this.ghostMode;
  }

  public triggerKnockout(): void {
    this.knockState = 'knocked';
    this.animTimer = 0;
    this.knockVel.set((Math.random() - 0.5) * 1.4, 2.7, 5.4);
    this.knockRot.set(-4.2, (Math.random() - 0.5) * 2.5, (Math.random() - 0.5) * 2.8);
  }

  public triggerCelebrate(): void {
    this.knockState = 'celebrate';
    this.animTimer = 0;
  }

  public resetState(): void {
    this.knockState = 'idle';
    this.animTimer = 0;
    this.bodyGroup.position.set(0, 0, 0);
    this.bodyGroup.rotation.set(0, 0, 0);
  }

  public update(dt: number, pose: BodyPose, fit: FitEvaluation | null): { splashed: boolean } {
    let splashed = false;

    if (this.knockState === 'knocked') {
      const prevY = this.bodyGroup.position.y;
      this.animTimer += dt;
      this.knockVel.y -= 9.8 * dt;
      this.bodyGroup.position.addScaledVector(this.knockVel, dt);
      this.bodyGroup.rotation.x += this.knockRot.x * dt;
      this.bodyGroup.rotation.y += this.knockRot.y * dt;
      this.bodyGroup.rotation.z += this.knockRot.z * dt;

      // Hit water surface behind platform (z > 1.2, y drops below -0.35)
      if (prevY >= -0.35 && this.bodyGroup.position.y < -0.35) {
        splashed = true;
      }
      if (this.bodyGroup.position.y < -1.1) {
        this.bodyGroup.position.y = -1.1;
        this.knockVel.multiplyScalar(0.85);
        this.knockRot.multiplyScalar(0.85);
      }
    } else if (this.knockState === 'celebrate') {
      this.animTimer += dt;
      const hop = Math.max(0, Math.sin(this.animTimer * 10.5)) * 0.22 * Math.max(0, 1 - this.animTimer * 0.9);
      this.bodyGroup.position.set(0, hop, 0);
      this.bodyGroup.rotation.set(0, 0, 0);
      if (this.animTimer > 1.1) {
        this.knockState = 'idle';
        this.bodyGroup.position.set(0, 0, 0);
      }
    }

    // Apply tracked pose joints
    const up = new THREE.Vector3(0, 1, 0);
    const vA = new THREE.Vector3();
    const vB = new THREE.Vector3();
    const dir = new THREE.Vector3();
    const mid = new THREE.Vector3();

    const applyStatusTint = (mat: THREE.MeshStandardMaterial, part: BodyPartGroup) => {
      if (!fit) {
        mat.emissive.setHex(0x000000);
        mat.emissiveIntensity = 0;
        return;
      }
      const st = fit.parts[part].status;
      if (st === 'hit') {
        mat.emissive.setHex(0xff1e56);
        mat.emissiveIntensity = 0.75;
      } else if (st === 'warning') {
        mat.emissive.setHex(0xffb703);
        mat.emissiveIntensity = 0.42;
      } else {
        mat.emissive.setHex(0x00f5a0);
        mat.emissiveIntensity = 0.14;
      }
    };

    // Head
    this.headGroup.position.set(pose.head.x, pose.head.y, 0);
    const headTilt = Math.atan2(pose.head.x - pose.neck.x, Math.max(0.05, pose.head.y - pose.neck.y));
    this.headGroup.rotation.z = -headTilt * 0.65;
    applyStatusTint(this.headMat, 'head');

    // Limbs (guarded against zero-length / NaN vectors)
    for (const limb of this.limbMeshes) {
      const a = pose[limb.a];
      const b = pose[limb.b];
      if (!Number.isFinite(a.x) || !Number.isFinite(a.y) || !Number.isFinite(b.x) || !Number.isFinite(b.y)) {
        continue;
      }
      vA.set(a.x, a.y, 0);
      vB.set(b.x, b.y, 0);
      dir.subVectors(vB, vA);
      const rawLen = dir.length();
      const len = Math.max(0.02, rawLen);
      mid.addVectors(vA, vB).multiplyScalar(0.5);

      limb.mesh.position.copy(mid);
      limb.mesh.scale.set(limb.radius, len, limb.radius);
      if (rawLen > 1e-4) {
        dir.divideScalar(rawLen);
        limb.mesh.quaternion.setFromUnitVectors(up, dir);
      } else {
        limb.mesh.quaternion.identity();
      }
      applyStatusTint(limb.mat, limb.part);
    }

    // Joints
    for (const [name, entry] of this.jointSpheres.entries()) {
      const p = pose[name];
      entry.mesh.position.set(p.x, p.y, 0);
      applyStatusTint(entry.mat, entry.part);
    }

    // Back number badge on torso
    const cx = (pose.neck.x + pose.pelvis.x) * 0.5;
    const cy = pose.pelvis.y + (pose.neck.y - pose.pelvis.y) * 0.58;
    const torsoTilt = Math.atan2(pose.neck.x - pose.pelvis.x, Math.max(0.1, pose.neck.y - pose.pelvis.y));
    this.chestBadge.position.set(cx, cy, 0.185);
    this.chestBadge.rotation.z = -torsoTilt;

    return { splashed };
  }
}

export class StudioScene {
  private readonly renderer: THREE.WebGLRenderer;
  private readonly scene: THREE.Scene;
  private readonly camera: THREE.PerspectiveCamera;
  private readonly avatar: ContestantAvatar;

  private readonly platformRingMat: THREE.MeshBasicMaterial;
  private readonly waterMesh: THREE.Mesh;
  private readonly spotlightBeams: THREE.Mesh[] = [];
  private readonly particles: Particle[] = [];
  private readonly activeWallContainer = new THREE.Group();

  // Shared particle geometries & materials so clearing/failing walls NEVER leaks WebGL resources!
  private readonly confettiGeo = new THREE.PlaneGeometry(0.14, 0.08);
  private readonly confettiMats = [0xff2e93, 0x00e5ff, 0xffbe0b, 0x00f5a0, 0xb347ff].map(
    (c) => new THREE.MeshBasicMaterial({ color: c, side: THREE.DoubleSide })
  );
  private readonly debrisGeo = new THREE.BoxGeometry(0.15, 0.15, 0.15);
  private readonly debrisMat = new THREE.MeshStandardMaterial({ color: 0xf8fafc, roughness: 0.7 });
  private readonly splashGeo = new THREE.SphereGeometry(0.11, 8, 8);
  private readonly splashMat = new THREE.MeshBasicMaterial({
    color: 0x90e0ef,
    transparent: true,
    opacity: 0.9,
  });

  private currentWall: BuiltWall | null = null;
  private time = 0;
  private shakeIntensity = 0;
  private flashColor = new THREE.Color(0x000000);
  private flashAmount = 0;
  private readonly ambientLight: THREE.HemisphereLight;
  private readonly stageSpot: THREE.SpotLight;

  constructor(container: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    const cw = Math.max(1, container.clientWidth);
    const ch = Math.max(1, container.clientHeight);
    this.renderer.setPixelRatio(this.getCappedPixelRatio(cw, ch));
    this.renderer.setSize(cw, ch);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.15;
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0b1026);
    this.scene.fog = new THREE.FogExp2(0x0b1026, 0.022);

    this.camera = new THREE.PerspectiveCamera(
      48,
      container.clientWidth / Math.max(1, container.clientHeight),
      0.1,
      90
    );
    // Elevated TV crane angle so you see cleanly OVER the character at the oncoming wall cutout
    this.camera.position.set(0, 2.48, 5.05);
    this.camera.lookAt(0, 1.24, -6.2);

    // Bright Japanese TV studio lighting
    this.ambientLight = new THREE.HemisphereLight(0xaad8ff, 0x1a1c38, 1.15);
    this.scene.add(this.ambientLight);

    const keyLight = new THREE.DirectionalLight(0xffffff, 1.65);
    keyLight.position.set(4.5, 9.5, 6.5);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.set(1024, 1024);
    keyLight.shadow.camera.near = 1;
    keyLight.shadow.camera.far = 35;
    keyLight.shadow.camera.left = -6;
    keyLight.shadow.camera.right = 6;
    keyLight.shadow.camera.top = 6;
    keyLight.shadow.camera.bottom = -2;
    this.scene.add(keyLight);

    const rimPink = new THREE.PointLight(0xff2e93, 28, 22, 1.5);
    rimPink.position.set(-4.5, 4.2, -3);
    this.scene.add(rimPink);

    const rimCyan = new THREE.PointLight(0x00e5ff, 28, 22, 1.5);
    rimCyan.position.set(4.5, 4.2, -3);
    this.scene.add(rimCyan);

    this.stageSpot = new THREE.SpotLight(0xffffff, 45, 24, Math.PI / 5, 0.45, 1.2);
    this.stageSpot.position.set(0, 7.5, 2.2);
    this.stageSpot.target.position.set(0, 1.0, 0);
    this.scene.add(this.stageSpot, this.stageSpot.target);

    // Build TV Studio set
    const { platformRingMat, waterMesh } = this.buildStudioSet();
    this.platformRingMat = platformRingMat;
    this.waterMesh = waterMesh;

    // Contestant avatar
    this.avatar = new ContestantAvatar();
    this.scene.add(this.avatar.root);

    // Container for approaching wall
    this.scene.add(this.activeWallContainer);

    window.addEventListener('resize', this.handleResize);
  }

  private buildStudioSet(): {
    platformRingMat: THREE.MeshBasicMaterial;
    waterMesh: THREE.Mesh;
  } {
    // 1. Contestant standing platform at z = 0
    const platCanvas = document.createElement('canvas');
    platCanvas.width = 512;
    platCanvas.height = 256;
    const pctx = platCanvas.getContext('2d')!;
    pctx.fillStyle = '#18223e';
    pctx.fillRect(0, 0, 512, 256);

    // Yellow/black safety hazard stripes along front and back edges
    pctx.fillStyle = '#ffbe0b';
    for (let x = -256; x < 768; x += 44) {
      pctx.beginPath();
      pctx.moveTo(x, 0);
      pctx.lineTo(x + 22, 0);
      pctx.lineTo(x + 4, 28);
      pctx.lineTo(x - 18, 28);
      pctx.closePath();
      pctx.fill();

      pctx.beginPath();
      pctx.moveTo(x, 228);
      pctx.lineTo(x + 22, 228);
      pctx.lineTo(x + 4, 256);
      pctx.lineTo(x - 18, 256);
      pctx.closePath();
      pctx.fill();
    }

    // Center standing footprints guide
    pctx.strokeStyle = 'rgba(0, 229, 255, 0.55)';
    pctx.lineWidth = 4;
    pctx.strokeRect(18, 36, 476, 184);
    pctx.fillStyle = 'rgba(255, 255, 255, 0.22)';
    pctx.font = 'bold 28px "Segoe UI", sans-serif';
    pctx.textAlign = 'center';
    pctx.fillText('POSE ZONE • ポーズエリア', 256, 138);

    const platTex = new THREE.CanvasTexture(platCanvas);
    platTex.colorSpace = THREE.SRGBColorSpace;

    const platform = new THREE.Mesh(
      new THREE.BoxGeometry(WALL_WIDTH + 0.5, 0.44, 1.55),
      new THREE.MeshStandardMaterial({ map: platTex, roughness: 0.4, metalness: 0.25 })
    );
    platform.position.set(0, -0.22, 0.05);
    platform.receiveShadow = true;
    this.scene.add(platform);

    // Live fit-status neon light strip framing the contestant platform
    const platformRingMat = new THREE.MeshBasicMaterial({ color: 0x00e5ff });
    const frontStrip = new THREE.Mesh(
      new THREE.BoxGeometry(WALL_WIDTH + 0.52, 0.05, 0.06),
      platformRingMat
    );
    frontStrip.position.set(0, -0.02, -0.73);
    const backStrip = new THREE.Mesh(
      new THREE.BoxGeometry(WALL_WIDTH + 0.52, 0.05, 0.06),
      platformRingMat
    );
    backStrip.position.set(0, -0.02, 0.83);
    this.scene.add(frontStrip, backStrip);

    // 2. Conveyor track runway leading from z = -25 to z = -0.75
    const trackLen = 25;
    const runway = new THREE.Mesh(
      new THREE.BoxGeometry(WALL_WIDTH + 0.9, 0.2, trackLen),
      new THREE.MeshStandardMaterial({
        color: 0x101830,
        roughness: 0.22,
        metalness: 0.65,
      })
    );
    runway.position.set(0, -0.1, -trackLen / 2 - 0.72);
    runway.receiveShadow = true;
    this.scene.add(runway);

    // Glowing side rails along the wall track
    const railMat = new THREE.MeshBasicMaterial({ color: 0x00e5ff });
    const railGeo = new THREE.BoxGeometry(0.1, 0.14, trackLen + 1.6);
    const leftRail = new THREE.Mesh(railGeo, railMat);
    leftRail.position.set(-WALL_WIDTH / 2 - 0.14, 0.04, -trackLen / 2);
    const rightRail = new THREE.Mesh(railGeo, railMat);
    rightRail.position.set(WALL_WIDTH / 2 + 0.14, 0.04, -trackLen / 2);
    this.scene.add(leftRail, rightRail);

    // Distance chevron lights along the runway
    const barMat = new THREE.MeshBasicMaterial({ color: 0x2ec4b6, transparent: true, opacity: 0.45 });
    for (let z = -2; z >= -24; z -= 2.5) {
      const bar = new THREE.Mesh(new THREE.BoxGeometry(WALL_WIDTH - 0.2, 0.015, 0.08), barMat);
      bar.position.set(0, 0.01, z);
      this.scene.add(bar);
    }

    // 3. Splash Pool behind the contestant (z = +0.85 to +7.0)
    const poolFloor = new THREE.Mesh(
      new THREE.BoxGeometry(9.5, 0.2, 7.0),
      new THREE.MeshStandardMaterial({ color: 0x004e64, roughness: 0.8 })
    );
    poolFloor.position.set(0, -1.4, 4.2);
    this.scene.add(poolFloor);

    const waterGeo = new THREE.PlaneGeometry(9.2, 6.4, 24, 16);
    waterGeo.rotateX(-Math.PI / 2);
    const waterMat = new THREE.MeshStandardMaterial({
      color: 0x00d4ff,
      emissive: 0x005f8a,
      emissiveIntensity: 0.45,
      roughness: 0.12,
      metalness: 0.35,
      transparent: true,
      opacity: 0.84,
    });
    const waterMesh = new THREE.Mesh(waterGeo, waterMat);
    waterMesh.position.set(0, -0.42, 4.05);
    this.scene.add(waterMesh);

    // Pool glowing border
    const poolRimMat = new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.35 });
    const leftPoolWall = new THREE.Mesh(new THREE.BoxGeometry(0.35, 0.9, 6.8), poolRimMat);
    leftPoolWall.position.set(-4.6, -0.55, 4.0);
    const rightPoolWall = new THREE.Mesh(new THREE.BoxGeometry(0.35, 0.9, 6.8), poolRimMat);
    rightPoolWall.position.set(4.6, -0.55, 4.0);
    this.scene.add(leftPoolWall, rightPoolWall);

    // 4. Overhead Japanese TV studio light arches along the runway
    const archMat = new THREE.MeshStandardMaterial({
      color: 0x1e294b,
      metalness: 0.72,
      roughness: 0.3,
    });
    const archColors = [0xff2e93, 0x00e5ff, 0xffbe0b, 0x9b5de5];
    for (let i = 0; i < 4; i++) {
      const z = -4.5 - i * 6.0;
      const archGroup = new THREE.Group();
      const postGeo = new THREE.BoxGeometry(0.28, 4.4, 0.28);
      const lp = new THREE.Mesh(postGeo, archMat);
      lp.position.set(-WALL_WIDTH / 2 - 0.75, 2.1, z);
      const rp = new THREE.Mesh(postGeo, archMat);
      rp.position.set(WALL_WIDTH / 2 + 0.75, 2.1, z);
      const beam = new THREE.Mesh(
        new THREE.BoxGeometry(WALL_WIDTH + 1.8, 0.3, 0.3),
        archMat
      );
      beam.position.set(0, 4.25, z);

      const neonMat = new THREE.MeshBasicMaterial({ color: archColors[i % archColors.length] });
      const neonTop = new THREE.Mesh(
        new THREE.BoxGeometry(WALL_WIDTH + 1.3, 0.08, 0.08),
        neonMat
      );
      neonTop.position.set(0, 4.08, z + 0.16);

      archGroup.add(lp, rp, beam, neonTop);
      this.scene.add(archGroup);
    }

    // 5. Back TV Studio Gate ("脳カベ / KABE POSE" portal at z = -25.5)
    const gateFrame = new THREE.Mesh(
      new THREE.BoxGeometry(WALL_WIDTH + 2.6, 5.2, 0.6),
      new THREE.MeshStandardMaterial({ color: 0x131a36, roughness: 0.4, metalness: 0.5 })
    );
    gateFrame.position.set(0, 2.5, -25.8);
    this.scene.add(gateFrame);

    // Studio marquee sign above the tunnel
    const signCanvas = document.createElement('canvas');
    signCanvas.width = 512;
    signCanvas.height = 128;
    const sctx = signCanvas.getContext('2d')!;
    const grad = sctx.createLinearGradient(0, 0, 512, 0);
    grad.addColorStop(0, '#ff2e93');
    grad.addColorStop(0.5, '#ffbe0b');
    grad.addColorStop(1, '#00e5ff');
    sctx.fillStyle = '#0f172a';
    sctx.fillRect(0, 0, 512, 128);
    sctx.strokeStyle = grad;
    sctx.lineWidth = 10;
    sctx.strokeRect(8, 8, 496, 112);
    sctx.fillStyle = '#ffffff';
    sctx.font = '900 46px "Segoe UI", sans-serif';
    sctx.textAlign = 'center';
    sctx.fillText('カベ・ポーズ！', 256, 62);
    sctx.fillStyle = '#ffbe0b';
    sctx.font = '800 22px "Segoe UI", sans-serif';
    sctx.fillText('HUMAN WALL SHOWDOWN', 256, 102);

    const signTex = new THREE.CanvasTexture(signCanvas);
    signTex.colorSpace = THREE.SRGBColorSpace;
    const signMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(4.4, 1.1),
      new THREE.MeshBasicMaterial({ map: signTex })
    );
    signMesh.position.set(0, 3.85, -25.4);
    this.scene.add(signMesh);

    // 6. Animated sweeping spotlight cones in the background
    const coneGeo = new THREE.ConeGeometry(1.7, 9.5, 16, 1, true);
    coneGeo.translate(0, -4.75, 0);
    const beamConfigs = [
      { x: -4.2, z: -15, color: 0xff2e93 },
      { x: 4.2, z: -15, color: 0x00e5ff },
      { x: -3.6, z: -8, color: 0xffbe0b },
      { x: 3.6, z: -8, color: 0x9b5de5 },
    ];
    for (const cfg of beamConfigs) {
      const mat = new THREE.MeshBasicMaterial({
        color: cfg.color,
        transparent: true,
        opacity: 0.08,
        side: THREE.DoubleSide,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      });
      const beam = new THREE.Mesh(coneGeo, mat);
      beam.position.set(cfg.x, 6.2, cfg.z);
      this.scene.add(beam);
      this.spotlightBeams.push(beam);
    }

    return { platformRingMat, waterMesh };
  }

  public setWall(wall: BuiltWall | null): void {
    if (this.currentWall) {
      this.activeWallContainer.remove(this.currentWall.group);
      this.currentWall.dispose();
      this.currentWall = null;
    }
    if (wall) {
      this.currentWall = wall;
      this.activeWallContainer.add(wall.group);
    }
  }

  public setWallZ(z: number): void {
    if (this.currentWall) {
      this.currentWall.group.position.z = z;
    }
  }

  public triggerPassEffect(): void {
    this.avatar.triggerCelebrate();
    this.flashColor.setHex(0x00f5a0);
    this.flashAmount = 0.8;
    this.spawnConfetti(55);
  }

  public triggerFailEffect(): void {
    this.avatar.triggerKnockout();
    this.shakeIntensity = 0.24;
    this.flashColor.setHex(0xff1e56);
    this.flashAmount = 0.9;
    this.spawnFoamDebris(26);
  }

  public resetAvatar(): void {
    this.avatar.resetState();
  }

  public toggleGhostAvatar(): boolean {
    const next = !this.avatar.isGhostMode();
    this.avatar.setGhostMode(next);
    return next;
  }

  private spawnConfetti(count: number): void {
    for (let i = 0; i < count; i++) {
      const mat = this.confettiMats[i % this.confettiMats.length];
      const mesh = new THREE.Mesh(this.confettiGeo, mat);
      mesh.position.set(
        (Math.random() - 0.5) * 3.0,
        1.4 + Math.random() * 1.4,
        (Math.random() - 0.5) * 0.8
      );
      this.scene.add(mesh);
      this.particles.push({
        mesh,
        vel: new THREE.Vector3(
          (Math.random() - 0.5) * 3.8,
          2.2 + Math.random() * 3.6,
          (Math.random() - 0.5) * 2.5
        ),
        rotVel: new THREE.Vector3(
          (Math.random() - 0.5) * 12,
          (Math.random() - 0.5) * 12,
          (Math.random() - 0.5) * 12
        ),
        life: 0,
        maxLife: 1.5 + Math.random() * 0.9,
        gravity: 5.5,
      });
    }
  }

  private spawnFoamDebris(count: number): void {
    for (let i = 0; i < count; i++) {
      const mesh = new THREE.Mesh(this.debrisGeo, this.debrisMat);
      mesh.position.set(
        (Math.random() - 0.5) * 1.8,
        0.7 + Math.random() * 1.4,
        0.15
      );
      this.scene.add(mesh);
      this.particles.push({
        mesh,
        vel: new THREE.Vector3(
          (Math.random() - 0.5) * 4.5,
          1.4 + Math.random() * 3.4,
          2.2 + Math.random() * 3.5
        ),
        rotVel: new THREE.Vector3(
          (Math.random() - 0.5) * 10,
          (Math.random() - 0.5) * 10,
          (Math.random() - 0.5) * 10
        ),
        life: 0,
        maxLife: 1.2 + Math.random() * 0.5,
        gravity: 9.8,
      });
    }
  }

  private spawnWaterSplash(x: number, z: number): void {
    for (let i = 0; i < 42; i++) {
      const mesh = new THREE.Mesh(this.splashGeo, this.splashMat);
      mesh.position.set(x + (Math.random() - 0.5) * 0.9, -0.35, z + (Math.random() - 0.5) * 0.8);
      const ang = Math.random() * Math.PI * 2;
      const spd = 1.2 + Math.random() * 3.2;
      this.scene.add(mesh);
      this.particles.push({
        mesh,
        vel: new THREE.Vector3(Math.cos(ang) * spd, 3.0 + Math.random() * 3.4, Math.sin(ang) * spd),
        rotVel: new THREE.Vector3(0, 0, 0),
        life: 0,
        maxLife: 0.85 + Math.random() * 0.45,
        gravity: 11.5,
      });
    }
  }

  public update(dt: number, pose: BodyPose, fit: FitEvaluation | null): void {
    this.time += dt;

    // Update avatar pose & physics
    const { splashed } = this.avatar.update(dt, pose, fit);
    if (splashed) {
      this.spawnWaterSplash(0, 2.3);
      this.shakeIntensity = Math.max(this.shakeIntensity, 0.16);
    }

    // Platform floor neon ring color reflects real-time pose fit
    if (fit) {
      if (fit.passing) {
        this.platformRingMat.color.setHex(0x00f5a0);
      } else if (fit.overallScore >= 65) {
        this.platformRingMat.color.setHex(0xffbe0b);
      } else {
        this.platformRingMat.color.setHex(0xff1e56);
      }
    } else {
      this.platformRingMat.color.setHex(0x00e5ff);
    }

    // Gentle animated water ripples
    const wPos = this.waterMesh.geometry.attributes.position;
    for (let i = 0; i < wPos.count; i++) {
      const x = wPos.getX(i);
      const z = wPos.getZ(i);
      const wave =
        Math.sin(x * 1.4 + this.time * 2.8) * 0.035 +
        Math.cos(z * 1.6 - this.time * 2.2) * 0.03;
      wPos.setY(i, wave);
    }
    wPos.needsUpdate = true;

    // Sweep background TV spotlights
    this.spotlightBeams.forEach((beam, i) => {
      beam.rotation.z = Math.sin(this.time * (0.9 + i * 0.25) + i * 1.7) * 0.35;
      beam.rotation.x = Math.cos(this.time * (0.7 + i * 0.15) + i) * 0.18;
    });

    // Update particles
    for (let i = this.particles.length - 1; i >= 0; i--) {
      const p = this.particles[i];
      p.life += dt;
      if (p.life >= p.maxLife) {
        this.scene.remove(p.mesh);
        this.particles.splice(i, 1);
        continue;
      }
      p.vel.y -= p.gravity * dt;
      p.mesh.position.addScaledVector(p.vel, dt);
      p.mesh.rotation.x += p.rotVel.x * dt;
      p.mesh.rotation.y += p.rotVel.y * dt;
      p.mesh.rotation.z += p.rotVel.z * dt;
      const scale = Math.max(0.01, 1 - p.life / p.maxLife);
      p.mesh.scale.setScalar(scale);
    }

    // Elevated TV crane camera framing + subtle sway + impact shake
    let camX = pose.pelvis.x * 0.22;
    let camY = 2.48 + Math.sin(this.time * 0.8) * 0.03;
    const camZ = 5.05;

    if (this.shakeIntensity > 0.001) {
      camX += (Math.random() - 0.5) * this.shakeIntensity;
      camY += (Math.random() - 0.5) * this.shakeIntensity;
      this.shakeIntensity = Math.max(0, this.shakeIntensity - dt * 0.9);
    }

    this.camera.position.lerp(new THREE.Vector3(camX, camY, camZ), 1 - Math.exp(-6 * dt));
    this.camera.lookAt(pose.pelvis.x * 0.14, 1.24, -6.2);

    // Stage flash decay
    if (this.flashAmount > 0.001) {
      this.stageSpot.color.lerpColors(new THREE.Color(0xffffff), this.flashColor, this.flashAmount);
      this.flashAmount = Math.max(0, this.flashAmount - dt * 1.6);
    } else {
      this.stageSpot.color.setHex(0xffffff);
    }

    this.renderer.render(this.scene, this.camera);
  }

  private getCappedPixelRatio(w: number, h: number): number {
    const maxPixels = 1920 * 1080;
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5);
    const pixels = Math.max(1, w * h * dpr * dpr);
    return pixels <= maxPixels ? dpr : Math.max(0.5, dpr * Math.sqrt(maxPixels / pixels));
  }

  private handleResize = (): void => {
    const parent = this.renderer.domElement.parentElement;
    if (!parent) return;
    const w = Math.max(1, parent.clientWidth);
    const h = Math.max(1, parent.clientHeight);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setPixelRatio(this.getCappedPixelRatio(w, h));
    this.renderer.setSize(w, h);
  };

  public dispose(): void {
    window.removeEventListener('resize', this.handleResize);
    this.setWall(null);
    this.renderer.dispose();
  }
}
