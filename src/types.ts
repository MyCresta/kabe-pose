export interface Vec2 {
  x: number;
  y: number;
}

export type JointName =
  | 'head'
  | 'neck'
  | 'pelvis'
  | 'leftShoulder'
  | 'leftElbow'
  | 'leftWrist'
  | 'rightShoulder'
  | 'rightElbow'
  | 'rightWrist'
  | 'leftHip'
  | 'leftKnee'
  | 'leftAnkle'
  | 'rightHip'
  | 'rightKnee'
  | 'rightAnkle';

export type BodyPose = Record<JointName, Vec2>;

export type TrackingMode = 'full-body' | 'upper-body';
export type InputSource = 'webcam' | 'demo';
export type Difficulty = 'easy' | 'normal' | 'hard';

export interface BodySegmentDef {
  a: JointName;
  b: JointName;
  radius: number;
  part: BodyPartGroup;
}

export type BodyPartGroup =
  | 'head'
  | 'torso'
  | 'leftArm'
  | 'rightArm'
  | 'leftLeg'
  | 'rightLeg';

export interface PoseTemplate {
  id: string;
  name: string;
  jpName: string;
  hint: string;
  difficulty: 1 | 2 | 3;
  modes: TrackingMode[];
  pose: BodyPose;
  /** Extra padding around the pose silhouette in meters */
  clearance: number;
  /** Accent color hex for the wall styling */
  wallColor: string;
  rimColor: string;
}

export interface PartFitStatus {
  part: BodyPartGroup;
  insideRatio: number; // 0..1
  status: 'clear' | 'warning' | 'hit';
}

export interface FitEvaluation {
  overallScore: number; // 0..100
  passing: boolean;
  parts: Record<BodyPartGroup, PartFitStatus>;
  hitPoints: Vec2[];
}

export interface TrackerState {
  source: InputSource;
  mode: TrackingMode;
  ready: boolean;
  cameraActive: boolean;
  personDetected: boolean;
  visibilityScore: number; // 0..1
  calibrated: boolean;
  error: string | null;
  statusText: string;
  pose: BodyPose;
  /** Normalized mirrored 0..1 landmarks for PiP skeleton drawing */
  rawMirroredLandmarks: Array<{ x: number; y: number; visibility: number }> | null;
}

export const WALL_WIDTH = 4.2;
export const WALL_HEIGHT = 2.65;
export const WALL_DEPTH = 0.38;

export const BODY_SEGMENTS: BodySegmentDef[] = [
  { a: 'pelvis', b: 'neck', radius: 0.175, part: 'torso' },
  { a: 'leftShoulder', b: 'rightShoulder', radius: 0.115, part: 'torso' },
  { a: 'leftHip', b: 'rightHip', radius: 0.125, part: 'torso' },
  { a: 'leftShoulder', b: 'leftHip', radius: 0.11, part: 'torso' },
  { a: 'rightShoulder', b: 'rightHip', radius: 0.11, part: 'torso' },

  { a: 'leftShoulder', b: 'leftElbow', radius: 0.072, part: 'leftArm' },
  { a: 'leftElbow', b: 'leftWrist', radius: 0.062, part: 'leftArm' },

  { a: 'rightShoulder', b: 'rightElbow', radius: 0.072, part: 'rightArm' },
  { a: 'rightElbow', b: 'rightWrist', radius: 0.062, part: 'rightArm' },

  { a: 'leftHip', b: 'leftKnee', radius: 0.095, part: 'leftLeg' },
  { a: 'leftKnee', b: 'leftAnkle', radius: 0.075, part: 'leftLeg' },

  { a: 'rightHip', b: 'rightKnee', radius: 0.095, part: 'rightLeg' },
  { a: 'rightKnee', b: 'rightAnkle', radius: 0.075, part: 'rightLeg' },
];

export const HEAD_RADIUS = 0.145;

export function createNeutralPose(): BodyPose {
  return {
    head: { x: 0, y: 1.72 },
    neck: { x: 0, y: 1.50 },
    pelvis: { x: 0, y: 0.98 },
    leftShoulder: { x: -0.24, y: 1.48 },
    leftElbow: { x: -0.32, y: 1.18 },
    leftWrist: { x: -0.36, y: 0.88 },
    rightShoulder: { x: 0.24, y: 1.48 },
    rightElbow: { x: 0.32, y: 1.18 },
    rightWrist: { x: 0.36, y: 0.88 },
    leftHip: { x: -0.15, y: 0.96 },
    leftKnee: { x: -0.18, y: 0.52 },
    leftAnkle: { x: -0.18, y: 0.08 },
    rightHip: { x: 0.15, y: 0.96 },
    rightKnee: { x: 0.18, y: 0.52 },
    rightAnkle: { x: 0.18, y: 0.08 },
  };
}

export function clonePose(p: BodyPose): BodyPose {
  const out = {} as BodyPose;
  for (const k of Object.keys(p) as JointName[]) {
    out[k] = { x: p[k].x, y: p[k].y };
  }
  return out;
}

export function lerpPose(a: BodyPose, b: BodyPose, t: number): BodyPose {
  const out = {} as BodyPose;
  const clamped = Math.max(0, Math.min(1, t));
  for (const k of Object.keys(a) as JointName[]) {
    out[k] = {
      x: a[k].x + (b[k].x - a[k].x) * clamped,
      y: a[k].y + (b[k].y - a[k].y) * clamped,
    };
  }
  return out;
}
