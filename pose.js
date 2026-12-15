// Present AI — pose extraction with MediaPipe Pose Landmarker, all in the browser.
import { PoseLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm";
const MODELS = {
  full: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task",
  heavy: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task",
};

const landmarkers = {};
let tsBase = 0;

export function loadModel(model = "heavy") {
  if (!landmarkers[model]) {
    landmarkers[model] = (async () => {
      const vision = await FilesetResolver.forVisionTasks(WASM);
      const opts = (delegate) => ({
        baseOptions: { modelAssetPath: MODELS[model], delegate },
        runningMode: "VIDEO",
        numPoses: 1,
        minPoseDetectionConfidence: 0.4,
        minPosePresenceConfidence: 0.4,
        minTrackingConfidence: 0.4,
      });
      try {
        return await PoseLandmarker.createFromOptions(vision, opts("GPU"));
      } catch (e) {
        console.warn("GPU delegate failed, using CPU", e);
        return await PoseLandmarker.createFromOptions(vision, opts("CPU"));
      }
    })();
  }
  return landmarkers[model];
}

function seek(video, t) {
  return new Promise((resolve) => {
    const done = () => { video.removeEventListener("seeked", done); resolve(); };
    video.addEventListener("seeked", done);
    video.currentTime = t;
  });
}

export async function waitForMetadata(video) {
  if (video.readyState >= 1 && video.duration) return;
  await new Promise((res, rej) => {
    video.addEventListener("loadedmetadata", res, { once: true });
    video.addEventListener("error", () => rej(new Error("This video format can't be played in this browser.")), { once: true });
  });
}

/**
 * Sample the video at `fps` and return pose frames.
 * onProgress(fraction, frameOrNull) is called after each sample.
 */
export async function extractPoses(video, { fps = 10, maxSide = 1920, model = "heavy", onProgress } = {}) {
  const landmarker = await loadModel(model);
  await waitForMetadata(video);
  const W = video.videoWidth, H = video.videoHeight;
  const scale = Math.min(1, maxSide / Math.max(W, H));
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(W * scale);
  canvas.height = Math.round(H * scale);
  const ctx = canvas.getContext("2d", { willReadFrequently: false });
  const frames = [];
  const dur = video.duration;
  const n = Math.max(1, Math.floor(dur * fps));
  // MediaPipe needs strictly increasing timestamps across *all* calls.
  tsBase += 100000;
  for (let i = 0; i < n; i++) {
    const t = Math.min(dur - 0.01, i / fps);
    await seek(video, t);
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const res = landmarker.detectForVideo(canvas, tsBase + Math.round(t * 1000));
    let frame = null;
    if (res.landmarks && res.landmarks[0] && res.worldLandmarks && res.worldLandmarks[0]) {
      frame = {
        t,
        lm: res.landmarks[0].map((p) => ({ x: p.x, y: p.y, z: p.z, visibility: p.visibility })),
        wl: res.worldLandmarks[0].map((p) => ({ x: p.x, y: p.y, z: p.z, visibility: p.visibility })),
        aspect: canvas.width / canvas.height,
      };
      frames.push(frame);
    }
    onProgress && onProgress((i + 1) / n, frame);
  }
  tsBase += Math.round(dur * 1000) + 1000;
  return frames;
}
