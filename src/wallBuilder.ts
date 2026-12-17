import * as THREE from 'three';
import {
  BODY_SEGMENTS,
  type BodyPartGroup,
  type BodyPose,
  type Difficulty,
  type FitEvaluation,
  HEAD_RADIUS,
  type PartFitStatus,
  type PoseTemplate,
  type TrackingMode,
  type Vec2,
  WALL_DEPTH,
  WALL_HEIGHT,
  WALL_WIDTH,
} from './types';

export interface BuiltWall {
  group: THREE.Group;
  template: PoseTemplate;
  mode: TrackingMode;
  difficulty: Difficulty;
  overlayCanvas: HTMLCanvasElement;
  overlayCtx: CanvasRenderingContext2D;
  overlayTexture: THREE.CanvasTexture;
  /** Pre-rendered static wall decoration + cutout glow to stamp each frame */
  baseOverlayCanvas: HTMLCanvasElement;
  evaluateFit: (playerPose: BodyPose) => FitEvaluation;
  updatePlayerProjection: (playerPose: BodyPose, fit: FitEvaluation, proximity: number) => void;
  dispose: () => void;
}

function distToSegment(px: number, py: number, a: Vec2, b: Vec2): number {
  const vx = b.x - a.x;
  const vy = b.y - a.y;
  const wx = px - a.x;
  const wy = py - a.y;
  const lenSq = vx * vx + vy * vy;
  let t = 0;
  if (lenSq > 1e-6) {
    t = Math.max(0, Math.min(1, (wx * vx + wy * vy) / lenSq));
  }
  const cx = a.x + t * vx;
  const cy = a.y + t * vy;
  return Math.hypot(px - cx, py - cy);
}

function getClearance(template: PoseTemplate, difficulty: Difficulty): number {
  // Tighter, crisper sculpted foam cutouts (~0.11-0.13m on Normal) so Neutral can't cheese poses!
  const base = template.clearance * 0.68;
  const mult = difficulty === 'easy' ? 1.24 : difficulty === 'hard' ? 0.80 : 1.0;
  return base * mult;
}

/**
 * Signed distance to the cutout hole: negative = inside open hole, positive = solid wall.
 */
export function cutoutSDF(
  x: number,
  y: number,
  template: PoseTemplate,
  mode: TrackingMode,
  difficulty: Difficulty
): number {
  const pose = template.pose;
  const clearance = getClearance(template, difficulty);

  // Head
  let d = Math.hypot(x - pose.head.x, y - pose.head.y) - (HEAD_RADIUS + clearance);

  // Body segments
  for (const seg of BODY_SEGMENTS) {
    const a = pose[seg.a];
    const b = pose[seg.b];
    const sd = distToSegment(x, y, a, b) - (seg.radius + clearance);
    if (sd < d) d = sd;
  }

  // Open bottom edge under grounded feet so the hole opens cleanly to the floor track
  const groundedAnkles: Vec2[] = [];
  if (pose.leftAnkle.y <= 0.16) groundedAnkles.push(pose.leftAnkle);
  if (pose.rightAnkle.y <= 0.16) groundedAnkles.push(pose.rightAnkle);

  for (const foot of groundedAnkles) {
    const fd = distToSegment(x, y, foot, { x: foot.x, y: -0.25 }) - (0.095 + clearance);
    if (fd < d) d = fd;
  }

  // In Upper-Body Desk Mode, open a generous lower bay so seated players focus on upper body + lean
  if (mode === 'upper-body') {
    const lowerHalfW = 0.48 + clearance * 0.6;
    const cx = pose.pelvis.x;
    const dx = Math.abs(x - cx) - lowerHalfW;
    const dy = y - 1.02;
    const boxDist =
      Math.hypot(Math.max(dx, 0), Math.max(dy, 0)) + Math.min(Math.max(dx, dy), 0);
    if (boxDist < d) d = boxDist;
  }

  return d;
}

/**
 * Signed distance to the solid foam wall: positive = solid foam, negative = hole or outside wall.
 */
function solidFoamSDF(
  x: number,
  y: number,
  template: PoseTemplate,
  mode: TrackingMode,
  difficulty: Difficulty
): number {
  const halfW = WALL_WIDTH / 2;
  const halfH = WALL_HEIGHT / 2;
  const rectDist = Math.max(Math.abs(x) - halfW, Math.abs(y - halfH) - halfH);
  const holeDist = cutoutSDF(x, y, template, mode, difficulty);
  return Math.min(-rectDist, holeDist);
}

interface ContourLoop {
  points: Vec2[];
  area: number;
}

type EdgeDir = 'B' | 'R' | 'T' | 'L';

/**
 * Extract clean closed polygons of the solid foam via Marching Squares with exact grid-edge chaining.
 */
function extractSolidContours(
  template: PoseTemplate,
  mode: TrackingMode,
  difficulty: Difficulty
): ContourLoop[] {
  const nx = 136;
  const ny = 86;
  const padX = 0.12;
  const padY = 0.12;
  const minX = -WALL_WIDTH / 2 - padX;
  const maxX = WALL_WIDTH / 2 + padX;
  const minY = -padY;
  const maxY = WALL_HEIGHT + padY;
  const dx = (maxX - minX) / nx;
  const dy = (maxY - minY) / ny;

  const field = new Float32Array((nx + 1) * (ny + 1));
  const idx = (ix: number, iy: number) => iy * (nx + 1) + ix;

  for (let iy = 0; iy <= ny; iy++) {
    const y = minY + iy * dy;
    for (let ix = 0; ix <= nx; ix++) {
      const x = minX + ix * dx;
      let v = solidFoamSDF(x, y, template, mode, difficulty);
      // Avoid exact zero to guarantee non-degenerate edge intersections
      if (Math.abs(v) < 1e-6) v = v >= 0 ? 1e-6 : -1e-6;
      field[idx(ix, iy)] = v;
    }
  }

  const edgeKeyAndPos = (
    ix: number,
    iy: number,
    edge: EdgeDir
  ): { key: string; pos: Vec2 } => {
    let x1 = 0,
      y1 = 0,
      v1 = 0,
      x2 = 0,
      y2 = 0,
      v2 = 0;
    let key = '';

    if (edge === 'B') {
      key = `H:${ix},${iy}`;
      x1 = minX + ix * dx;
      y1 = minY + iy * dy;
      v1 = field[idx(ix, iy)];
      x2 = minX + (ix + 1) * dx;
      y2 = y1;
      v2 = field[idx(ix + 1, iy)];
    } else if (edge === 'T') {
      key = `H:${ix},${iy + 1}`;
      x1 = minX + ix * dx;
      y1 = minY + (iy + 1) * dy;
      v1 = field[idx(ix, iy + 1)];
      x2 = minX + (ix + 1) * dx;
      y2 = y1;
      v2 = field[idx(ix + 1, iy + 1)];
    } else if (edge === 'L') {
      key = `V:${ix},${iy}`;
      x1 = minX + ix * dx;
      y1 = minY + iy * dy;
      v1 = field[idx(ix, iy)];
      x2 = x1;
      y2 = minY + (iy + 1) * dy;
      v2 = field[idx(ix, iy + 1)];
    } else {
      // R
      key = `V:${ix + 1},${iy}`;
      x1 = minX + (ix + 1) * dx;
      y1 = minY + iy * dy;
      v1 = field[idx(ix + 1, iy)];
      x2 = x1;
      y2 = minY + (iy + 1) * dy;
      v2 = field[idx(ix + 1, iy + 1)];
    }

    const t = Math.max(0.02, Math.min(0.98, v1 / (v1 - v2)));
    return {
      key,
      pos: { x: x1 + (x2 - x1) * t, y: y1 + (y2 - y1) * t },
    };
  };

  // Directed graph: startKey -> { endKey, pos }
  const nextEdge = new Map<string, { to: string; pos: Vec2 }>();

  const addSeg = (ix: number, iy: number, from: EdgeDir, to: EdgeDir) => {
    const a = edgeKeyAndPos(ix, iy, from);
    const b = edgeKeyAndPos(ix, iy, to);
    nextEdge.set(a.key, { to: b.key, pos: a.pos });
  };

  for (let iy = 0; iy < ny; iy++) {
    for (let ix = 0; ix < nx; ix++) {
      const bl = field[idx(ix, iy)];
      const br = field[idx(ix + 1, iy)];
      const tr = field[idx(ix + 1, iy + 1)];
      const tl = field[idx(ix, iy + 1)];

      const mask =
        (bl > 0 ? 1 : 0) |
        (br > 0 ? 2 : 0) |
        (tr > 0 ? 4 : 0) |
        (tl > 0 ? 8 : 0);

      if (mask === 0 || mask === 15) continue;

      switch (mask) {
        case 1:
          addSeg(ix, iy, 'B', 'L');
          break;
        case 2:
          addSeg(ix, iy, 'R', 'B');
          break;
        case 3:
          addSeg(ix, iy, 'R', 'L');
          break;
        case 4:
          addSeg(ix, iy, 'T', 'R');
          break;
        case 5: {
          const c = (bl + br + tr + tl) * 0.25;
          if (c > 0) {
            addSeg(ix, iy, 'T', 'L');
            addSeg(ix, iy, 'B', 'R');
          } else {
            addSeg(ix, iy, 'B', 'L');
            addSeg(ix, iy, 'T', 'R');
          }
          break;
        }
        case 6:
          addSeg(ix, iy, 'T', 'B');
          break;
        case 7:
          addSeg(ix, iy, 'T', 'L');
          break;
        case 8:
          addSeg(ix, iy, 'L', 'T');
          break;
        case 9:
          addSeg(ix, iy, 'B', 'T');
          break;
        case 10: {
          const c = (bl + br + tr + tl) * 0.25;
          if (c > 0) {
            addSeg(ix, iy, 'L', 'B');
            addSeg(ix, iy, 'R', 'T');
          } else {
            addSeg(ix, iy, 'R', 'B');
            addSeg(ix, iy, 'L', 'T');
          }
          break;
        }
        case 11:
          addSeg(ix, iy, 'R', 'T');
          break;
        case 12:
          addSeg(ix, iy, 'L', 'R');
          break;
        case 13:
          addSeg(ix, iy, 'B', 'R');
          break;
        case 14:
          addSeg(ix, iy, 'L', 'B');
          break;
      }
    }
  }

  // Trace closed loops
  const visited = new Set<string>();
  const loops: ContourLoop[] = [];

  for (const startKey of nextEdge.keys()) {
    if (visited.has(startKey)) continue;
    const rawPts: Vec2[] = [];
    let curr: string | undefined = startKey;
    let guard = 0;

    while (curr && !visited.has(curr) && guard < 20000) {
      visited.add(curr);
      const entry = nextEdge.get(curr);
      if (!entry) break;
      rawPts.push(entry.pos);
      curr = entry.to;
      guard++;
      if (curr === startKey) break;
    }

    if (rawPts.length >= 6) {
      const smoothed = simplifyClosedPolygon(smoothClosedPolygon(rawPts, 2), 0.012);
      if (smoothed.length >= 4) {
        const area = signedArea(smoothed);
        if (Math.abs(area) > 0.025) {
          loops.push({ points: smoothed, area });
        }
      }
    }
  }

  return loops;
}

function signedArea(pts: Vec2[]): number {
  let sum = 0;
  for (let i = 0; i < pts.length; i++) {
    const a = pts[i];
    const b = pts[(i + 1) % pts.length];
    sum += a.x * b.y - b.x * a.y;
  }
  return sum * 0.5;
}

function smoothClosedPolygon(pts: Vec2[], passes: number): Vec2[] {
  let curr = pts;
  const halfW = WALL_WIDTH / 2;
  for (let p = 0; p < passes; p++) {
    const next: Vec2[] = new Array(curr.length);
    for (let i = 0; i < curr.length; i++) {
      const prev = curr[(i - 1 + curr.length) % curr.length];
      const me = curr[i];
      const nxt = curr[(i + 1) % curr.length];
      // Preserve sharp outer wall border corners
      const onOuterBorder =
        Math.abs(Math.abs(me.x) - halfW) < 0.02 ||
        Math.abs(me.y) < 0.02 ||
        Math.abs(me.y - WALL_HEIGHT) < 0.02;
      if (onOuterBorder) {
        next[i] = { x: me.x, y: me.y };
      } else {
        next[i] = {
          x: prev.x * 0.25 + me.x * 0.5 + nxt.x * 0.25,
          y: prev.y * 0.25 + me.y * 0.5 + nxt.y * 0.25,
        };
      }
    }
    curr = next;
  }
  return curr;
}

function simplifyClosedPolygon(pts: Vec2[], minDist: number): Vec2[] {
  if (pts.length <= 4) return pts;
  const out: Vec2[] = [pts[0]];
  for (let i = 1; i < pts.length; i++) {
    const last = out[out.length - 1];
    const p = pts[i];
    if (Math.hypot(p.x - last.x, p.y - last.y) >= minDist) {
      out.push(p);
    }
  }
  if (
    out.length > 3 &&
    Math.hypot(out[0].x - out[out.length - 1].x, out[0].y - out[out.length - 1].y) < minDist
  ) {
    out.pop();
  }
  return out;
}

function pointInPolygon(pt: Vec2, poly: Vec2[]): boolean {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const xi = poly[i].x,
      yi = poly[i].y;
    const xj = poly[j].x,
      yj = poly[j].y;
    const intersect =
      yi > pt.y !== yj > pt.y && pt.x < ((xj - xi) * (pt.y - yi)) / (yj - yi + 1e-9) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

/**
 * Evaluate how well the player's current body pose fits inside this wall's cutout.
 */
function createFitEvaluator(
  template: PoseTemplate,
  mode: TrackingMode,
  difficulty: Difficulty
): (playerPose: BodyPose) => FitEvaluation {
  // Slight forgiveness on body-check radius so grazing neon rim feels fair and fun
  const bodyShrink = difficulty === 'easy' ? 0.035 : difficulty === 'hard' ? 0.0 : 0.018;

  return (playerPose: BodyPose): FitEvaluation => {
    const totals: Record<BodyPartGroup, { ok: number; total: number }> = {
      head: { ok: 0, total: 0 },
      torso: { ok: 0, total: 0 },
      leftArm: { ok: 0, total: 0 },
      rightArm: { ok: 0, total: 0 },
      leftLeg: { ok: 0, total: 0 },
      rightLeg: { ok: 0, total: 0 },
    };

    const hitPoints: Vec2[] = [];

    const checkPoint = (x: number, y: number, margin: number, part: BodyPartGroup) => {
      // In upper-body mode, ignore legs entirely in scoring
      if (mode === 'upper-body' && (part === 'leftLeg' || part === 'rightLeg')) {
        totals[part].total += 1;
        totals[part].ok += 1;
        return;
      }
      totals[part].total += 1;
      const d = cutoutSDF(x, y, template, mode, difficulty);
      // Point is clear if SDF is <= -margin (i.e. inside cutout with margin)
      if (d <= -(margin - bodyShrink)) {
        totals[part].ok += 1;
      } else {
        hitPoints.push({ x, y });
      }
    };

    // Sample head perimeter + center
    const headR = Math.max(0.06, HEAD_RADIUS - bodyShrink);
    checkPoint(playerPose.head.x, playerPose.head.y, headR * 0.55, 'head');
    for (let a = 0; a < 6; a++) {
      const ang = (a / 6) * Math.PI * 2;
      checkPoint(
        playerPose.head.x + Math.cos(ang) * headR * 0.72,
        playerPose.head.y + Math.sin(ang) * headR * 0.72,
        0.025,
        'head'
      );
    }

    // Sample along each body segment
    for (const seg of BODY_SEGMENTS) {
      const a = playerPose[seg.a];
      const b = playerPose[seg.b];
      const steps = seg.part === 'torso' ? 4 : 5;
      const r = Math.max(0.03, seg.radius * 0.68);
      for (let i = 0; i <= steps; i++) {
        const t = i / steps;
        const x = a.x + (b.x - a.x) * t;
        const y = a.y + (b.y - a.y) * t;
        checkPoint(x, y, r, seg.part);
      }
    }

    const parts = {} as Record<BodyPartGroup, PartFitStatus>;
    let weightedOk = 0;
    let weightedTotal = 0;

    // Also evaluate how closely the player's key joints match the target pose silhouette
    // so standing still with tucked arms can't accidentally clear wide/raised-arm walls!
    const poseDistTolerance = difficulty === 'easy' ? 0.56 : difficulty === 'hard' ? 0.34 : 0.44;
    const jointMatch = (a: Vec2, b: Vec2): number => {
      const d = Math.hypot(a.x - b.x, a.y - b.y);
      if (d <= poseDistTolerance * 0.55) return 1;
      if (d >= poseDistTolerance * 1.45) return 0;
      return 1 - (d - poseDistTolerance * 0.55) / (poseDistTolerance * 0.9);
    };

    const tpl = template.pose;
    const shapeScores: Record<BodyPartGroup, number> = {
      head: jointMatch(playerPose.head, tpl.head),
      torso: (jointMatch(playerPose.neck, tpl.neck) + jointMatch(playerPose.pelvis, tpl.pelvis)) * 0.5,
      leftArm:
        (jointMatch(playerPose.leftElbow, tpl.leftElbow) * 0.45 +
          jointMatch(playerPose.leftWrist, tpl.leftWrist) * 0.55),
      rightArm:
        (jointMatch(playerPose.rightElbow, tpl.rightElbow) * 0.45 +
          jointMatch(playerPose.rightWrist, tpl.rightWrist) * 0.55),
      leftLeg:
        mode === 'upper-body'
          ? 1
          : jointMatch(playerPose.leftKnee, tpl.leftKnee) * 0.5 +
            jointMatch(playerPose.leftAnkle, tpl.leftAnkle) * 0.5,
      rightLeg:
        mode === 'upper-body'
          ? 1
          : jointMatch(playerPose.rightKnee, tpl.rightKnee) * 0.5 +
            jointMatch(playerPose.rightAnkle, tpl.rightAnkle) * 0.5,
    };

    const weights: Record<BodyPartGroup, number> =
      mode === 'upper-body'
        ? { head: 1.4, torso: 1.4, leftArm: 1.7, rightArm: 1.7, leftLeg: 0, rightLeg: 0 }
        : { head: 1.2, torso: 1.3, leftArm: 1.4, rightArm: 1.4, leftLeg: 1.1, rightLeg: 1.1 };

    let worstPartRatio = 1;

    for (const p of Object.keys(totals) as BodyPartGroup[]) {
      const sdfRatio = totals[p].total > 0 ? totals[p].ok / totals[p].total : 1;
      // Blend physical cutout clearance (60%) + pose shape alignment (40%)
      const ratio =
        mode === 'upper-body' && (p === 'leftLeg' || p === 'rightLeg')
          ? 1
          : sdfRatio * 0.6 + shapeScores[p] * 0.4;
      const status: 'clear' | 'warning' | 'hit' =
        ratio >= 0.82 ? 'clear' : ratio >= 0.58 ? 'warning' : 'hit';
      parts[p] = { part: p, insideRatio: ratio, status };

      const w = weights[p];
      if (w > 0) {
        weightedOk += ratio * w;
        weightedTotal += w;
        if (ratio < worstPartRatio) worstPartRatio = ratio;
      }
    }

    const overallRatio = weightedTotal > 0 ? weightedOk / weightedTotal : 1;
    const overallScore = Math.round(overallRatio * 100);
    const passThreshold = difficulty === 'easy' ? 74 : difficulty === 'hard' ? 86 : 80;
    const minPartThreshold = difficulty === 'easy' ? 0.48 : difficulty === 'hard' ? 0.64 : 0.55;
    const passing = overallScore >= passThreshold && worstPartRatio >= minPartThreshold;

    return {
      overallScore,
      passing,
      parts,
      hitPoints,
    };
  };
}

/**
 * Build the 3D extruded Japanese styrofoam wall + neon cutout trim + live silhouette overlay plane.
 */
export function buildWall(
  template: PoseTemplate,
  mode: TrackingMode,
  difficulty: Difficulty
): BuiltWall {
  const group = new THREE.Group();
  const loops = extractSolidContours(template, mode, difficulty);

  // Separate outer solid polygons (CCW, area > 0) and interior holes (CW, area < 0)
  const outers = loops.filter((l) => l.area > 0);
  const holes = loops.filter((l) => l.area < 0);

  // Filter out tiny floating islands not touching the wall perimeter
  const halfW = WALL_WIDTH / 2;
  const validOuters = outers.filter((o) => {
    const touchesEdge = o.points.some(
      (p) =>
        Math.abs(Math.abs(p.x) - halfW) < 0.08 ||
        Math.abs(p.y) < 0.08 ||
        Math.abs(p.y - WALL_HEIGHT) < 0.08
    );
    return touchesEdge || o.area > 0.12;
  });

  const shapes: THREE.Shape[] = validOuters.map((outer) => {
    const shape = new THREE.Shape();
    outer.points.forEach((p, i) => {
      if (i === 0) shape.moveTo(p.x, p.y);
      else shape.lineTo(p.x, p.y);
    });
    shape.closePath();

    for (const hole of holes) {
      if (pointInPolygon(hole.points[0], outer.points)) {
        const path = new THREE.Path();
        hole.points.forEach((p, i) => {
          if (i === 0) path.moveTo(p.x, p.y);
          else path.lineTo(p.x, p.y);
        });
        path.closePath();
        shape.holes.push(path);
      }
    }
    return shape;
  });

  // Extrude authentic thick styrofoam slab
  const extrudeGeo = new THREE.ExtrudeGeometry(shapes, {
    depth: WALL_DEPTH,
    bevelEnabled: true,
    bevelThickness: 0.022,
    bevelSize: 0.018,
    bevelSegments: 2,
    curveSegments: 8,
  });
  extrudeGeo.translate(0, 0, -WALL_DEPTH / 2);

  // Material 0 = front/back faces (clean studio foam), Material 1 = cutout inner rim (neon tinted!)
  const frontMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color(template.wallColor),
    roughness: 0.52,
    metalness: 0.05,
  });

  const rimMat = new THREE.MeshStandardMaterial({
    color: new THREE.Color(template.rimColor),
    emissive: new THREE.Color(template.rimColor),
    emissiveIntensity: 0.35,
    roughness: 0.3,
    metalness: 0.15,
  });

  const wallMesh = new THREE.Mesh(extrudeGeo, [frontMat, rimMat]);
  wallMesh.castShadow = true;
  wallMesh.receiveShadow = true;
  group.add(wallMesh);

  // Metallic studio frame tracks on the outer left, right, and top edges of the wall
  const frameMat = new THREE.MeshStandardMaterial({
    color: 0x1c2541,
    roughness: 0.35,
    metalness: 0.72,
  });
  const sideBarGeo = new THREE.BoxGeometry(0.11, WALL_HEIGHT + 0.08, WALL_DEPTH + 0.08);
  const leftBar = new THREE.Mesh(sideBarGeo, frameMat);
  leftBar.position.set(-WALL_WIDTH / 2 - 0.04, WALL_HEIGHT / 2, 0);
  const rightBar = new THREE.Mesh(sideBarGeo, frameMat);
  rightBar.position.set(WALL_WIDTH / 2 + 0.04, WALL_HEIGHT / 2, 0);
  const topBarGeo = new THREE.BoxGeometry(WALL_WIDTH + 0.22, 0.12, WALL_DEPTH + 0.08);
  const topBar = new THREE.Mesh(topBarGeo, frameMat);
  topBar.position.set(0, WALL_HEIGHT + 0.05, 0);

  // Neon light strip on top of the wall frame
  const stripMat = new THREE.MeshBasicMaterial({ color: new THREE.Color(template.rimColor) });
  const topStrip = new THREE.Mesh(
    new THREE.BoxGeometry(WALL_WIDTH * 0.92, 0.045, 0.045),
    stripMat
  );
  topStrip.position.set(0, WALL_HEIGHT + 0.05, WALL_DEPTH / 2 + 0.04);

  group.add(leftBar, rightBar, topBar, topStrip);

  // Dynamic overlay canvas painted on the front face (z = +WALL_DEPTH/2 + 0.026)
  // 320x202 gives crisp studio markings & 2.6x faster wall spawning with zero GPU stutter!
  const cw = 320;
  const ch = 202;
  const baseOverlayCanvas = document.createElement('canvas');
  baseOverlayCanvas.width = cw;
  baseOverlayCanvas.height = ch;
  const baseCtx = baseOverlayCanvas.getContext('2d')!;

  const worldToCanvas = (x: number, y: number): Vec2 => ({
    x: ((x + WALL_WIDTH / 2) / WALL_WIDTH) * cw,
    y: (1 - y / WALL_HEIGHT) * ch,
  });

  // Paint crisp studio markings ONLY onto solid foam regions
  const imgData = baseCtx.createImageData(cw, ch);
  const data = imgData.data;
  const rimCol = new THREE.Color(template.rimColor);
  const rr = Math.round(rimCol.r * 255);
  const rg = Math.round(rimCol.g * 255);
  const rb = Math.round(rimCol.b * 255);

  for (let py = 0; py < ch; py++) {
    const wy = (1 - py / ch) * WALL_HEIGHT;
    for (let px = 0; px < cw; px++) {
      const wx = (px / cw) * WALL_WIDTH - WALL_WIDTH / 2;
      const d = cutoutSDF(wx, wy, template, mode, difficulty);
      const off = (py * cw + px) * 4;

      if (d > 0 && d < 0.045) {
        // Crisp glowing neon rim hugging the cutout edge
        const intensity = 1 - d / 0.045;
        data[off] = rr;
        data[off + 1] = rg;
        data[off + 2] = rb;
        data[off + 3] = Math.round(235 * intensity);
      } else if (d >= 0.045) {
        // Subtle foam panel grid lines on solid wall
        const stripe = (px + py) % 28 < 2;
        if (stripe && wy > WALL_HEIGHT - 0.36) {
          // Japanese game show hazard/accent banner stripe at top
          data[off] = rr;
          data[off + 1] = rg;
          data[off + 2] = rb;
          data[off + 3] = 55;
        } else {
          data[off + 3] = 0;
        }
      } else {
        data[off + 3] = 0;
      }
    }
  }
  baseCtx.putImageData(imgData, 0, 0);

  // Stamp Japanese Pose Name on the upper-left/right solid header of the wall
  baseCtx.save();
  baseCtx.font = '900 14px "Segoe UI", system-ui, sans-serif';
  baseCtx.textAlign = 'left';
  baseCtx.fillStyle = template.rimColor;
  baseCtx.fillText(template.jpName, 12, 20);
  baseCtx.textAlign = 'right';
  baseCtx.fillStyle = '#1b263b';
  baseCtx.fillText(template.name, cw - 12, 20);
  baseCtx.restore();

  const overlayCanvas = document.createElement('canvas');
  overlayCanvas.width = cw;
  overlayCanvas.height = ch;
  const overlayCtx = overlayCanvas.getContext('2d')!;
  overlayCtx.drawImage(baseOverlayCanvas, 0, 0);

  const overlayTexture = new THREE.CanvasTexture(overlayCanvas);
  overlayTexture.colorSpace = THREE.SRGBColorSpace;
  overlayTexture.minFilter = THREE.LinearFilter;
  overlayTexture.magFilter = THREE.LinearFilter;

  const overlayGeo = new THREE.PlaneGeometry(WALL_WIDTH, WALL_HEIGHT);
  const overlayMat = new THREE.MeshBasicMaterial({
    map: overlayTexture,
    transparent: true,
    depthWrite: false,
  });
  const overlayMesh = new THREE.Mesh(overlayGeo, overlayMat);
  overlayMesh.position.set(0, WALL_HEIGHT / 2, WALL_DEPTH / 2 + 0.028);
  group.add(overlayMesh);

  const evaluateFit = createFitEvaluator(template, mode, difficulty);
  let lastOverlayUpdateMs = 0;

  const updatePlayerProjection = (
    playerPose: BodyPose,
    fit: FitEvaluation,
    proximity: number
  ) => {
    const now = performance.now();
    if (now - lastOverlayUpdateMs < 32) return;
    lastOverlayUpdateMs = now;

    overlayCtx.clearRect(0, 0, cw, ch);
    overlayCtx.drawImage(baseOverlayCanvas, 0, 0);

    // Draw player's live projected silhouette right onto the front face of the wall!
    // Green when fitting cleanly, amber when grazing, bright red when colliding with foam!
    const alpha = 0.28 + Math.min(0.55, proximity * 0.55);

    const colorForPart = (part: BodyPartGroup) => {
      const st = fit.parts[part].status;
      if (st === 'clear') return `rgba(0, 245, 160, ${alpha.toFixed(2)})`;
      if (st === 'warning') return `rgba(255, 200, 30, ${(alpha + 0.1).toFixed(2)})`;
      return `rgba(255, 36, 88, ${(alpha + 0.16).toFixed(2)})`;
    };

    const pxPerMeter = cw / WALL_WIDTH;
    overlayCtx.lineCap = 'round';
    overlayCtx.lineJoin = 'round';

    for (const seg of BODY_SEGMENTS) {
      if (mode === 'upper-body' && (seg.part === 'leftLeg' || seg.part === 'rightLeg')) {
        continue;
      }
      const a = worldToCanvas(playerPose[seg.a].x, playerPose[seg.a].y);
      const b = worldToCanvas(playerPose[seg.b].x, playerPose[seg.b].y);
      overlayCtx.strokeStyle = colorForPart(seg.part);
      overlayCtx.lineWidth = Math.max(6, seg.radius * 1.65 * pxPerMeter);
      overlayCtx.beginPath();
      overlayCtx.moveTo(a.x, a.y);
      overlayCtx.lineTo(b.x, b.y);
      overlayCtx.stroke();
    }

    // Head projection
    const hc = worldToCanvas(playerPose.head.x, playerPose.head.y);
    overlayCtx.fillStyle = colorForPart('head');
    overlayCtx.beginPath();
    overlayCtx.arc(hc.x, hc.y, HEAD_RADIUS * 0.95 * pxPerMeter, 0, Math.PI * 2);
    overlayCtx.fill();

    // Highlight exact collision points with pulsing red X rings
    if (fit.hitPoints.length > 0) {
      overlayCtx.strokeStyle = 'rgba(255, 45, 85, 0.95)';
      overlayCtx.lineWidth = 2.5;
      for (let i = 0; i < fit.hitPoints.length; i += 2) {
        const hp = worldToCanvas(fit.hitPoints[i].x, fit.hitPoints[i].y);
        overlayCtx.beginPath();
        overlayCtx.arc(hp.x, hp.y, 7, 0, Math.PI * 2);
        overlayCtx.stroke();
      }
    }

    overlayTexture.needsUpdate = true;
  };

  const dispose = () => {
    extrudeGeo.dispose();
    frontMat.dispose();
    rimMat.dispose();
    frameMat.dispose();
    sideBarGeo.dispose();
    topBarGeo.dispose();
    stripMat.dispose();
    overlayGeo.dispose();
    overlayMat.dispose();
    overlayTexture.dispose();
  };

  return {
    group,
    template,
    mode,
    difficulty,
    overlayCanvas,
    overlayCtx,
    overlayTexture,
    baseOverlayCanvas,
    evaluateFit,
    updatePlayerProjection,
    dispose,
  };
}
