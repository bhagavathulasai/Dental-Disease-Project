// Runs the DentalVision models in the browser with ONNX Runtime Web: first a check that the
// photo shows teeth or a mouth, then the disease classifier. No server or API key is involved.
// The photo is processed on this device and never uploaded anywhere.
import * as ort from "./vendor/ort.bundle.min.js";

// Only the .wasm file is separate; the loader code is built into the bundle.
ort.env.wasm.wasmPaths = {
  wasm: new URL("./vendor/ort-wasm-simd-threaded.wasm", import.meta.url).href,
};
ort.env.wasm.numThreads = 1; // Static hosting is not cross-origin isolated, so no threads.

export const LOW_CONFIDENCE = 0.6;

let session = null; // disease classifier
let validator = null; // "is this a dental photo?" check
let info = null;

/** Load model.json (labels, input sizes, threshold, test results) and both models. */
export async function loadModel(onProgress = () => {}) {
  if (session) return info;
  info = await (await fetch(new URL("./model.json", import.meta.url))).json();
  const options = { executionProviders: ["wasm"] };
  const check = await download(new URL("./validator.onnx", import.meta.url), (f) => onProgress(f * 0.4));
  validator = await ort.InferenceSession.create(check, options);
  const bytes = await download(new URL("./model.onnx", import.meta.url), (f) => onProgress(0.4 + f * 0.6));
  session = await ort.InferenceSession.create(bytes, options);
  return info;
}

async function download(url, onProgress) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Could not download the model (HTTP ${response.status}).`);
  const total = Number(response.headers.get("content-length")) || 0;
  if (!response.body || !total) return new Uint8Array(await response.arrayBuffer());
  const reader = response.body.getReader();
  const chunks = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.length;
    onProgress(received / total);
  }
  const bytes = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) { bytes.set(chunk, offset); offset += chunk.length; }
  return bytes;
}

/**
 * Check and classify an image File or Blob. Returns { isDental: false, dentalScore } for
 * unrelated photos; otherwise also the label, confidence and all probabilities.
 */
export async function analyse(blob) {
  if (!session || !validator) throw new Error("The model is not loaded yet.");
  const bitmap = await createImageBitmap(blob, { imageOrientation: "from-image" });
  const canvas = document.createElement("canvas");
  canvas.width = bitmap.width;
  canvas.height = bitmap.height;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.drawImage(bitmap, 0, 0);
  bitmap.close();
  const rgba = context.getImageData(0, 0, canvas.width, canvas.height).data;
  const dentalScore = await dentalScorePixels(rgba, canvas.width, canvas.height);
  if (!(dentalScore >= info.validator.threshold)) return { isDental: false, dentalScore };
  const result = await classifyPixels(rgba, canvas.width, canvas.height);
  return { isDental: true, dentalScore, ...result };
}

/** Probability (0 to 1) that raw RGBA pixels show teeth or the inside of a mouth. */
async function dentalScorePixels(rgba, width, height) {
  const [outH, outW] = info.validator.image_size;
  const tensor = new ort.Tensor("float32", preprocess(rgba, width, height, outW, outH), [1, outH, outW, 3]);
  const output = await validator.run({ [validator.inputNames[0]]: tensor });
  return output[validator.outputNames[0]].data[0];
}

/** Classify raw RGBA pixels, without the dental check. */
export async function classifyPixels(rgba, width, height) {
  const [outH, outW] = info.image_size;
  const input = preprocess(rgba, width, height, outW, outH);
  const tensor = new ort.Tensor("float32", input, [1, outH, outW, 3]);
  const output = await session.run({ [session.inputNames[0]]: tensor });
  const scores = Array.from(output[session.outputNames[0]].data);
  const probabilities = Object.fromEntries(info.class_names.map((name, i) => [name, scores[i]]));
  const best = scores.indexOf(Math.max(...scores));
  return {
    label: info.class_names[best],
    confidence: scores[best],
    lowConfidence: scores[best] < LOW_CONFIDENCE,
    probabilities,
  };
}

/**
 * Resize RGBA pixels to outW x outH RGB floats in [0, 1], matching the
 * training pipeline (OpenCV INTER_AREA resize, then divide by 255).
 */
export function preprocess(rgba, width, height, outW, outH) {
  const xWeights = areaWeights(width, outW);
  const yWeights = areaWeights(height, outH);

  // Horizontal pass: height rows x outW columns x 3 channels.
  const rows = new Float32Array(height * outW * 3);
  for (let y = 0; y < height; y++) {
    for (let ox = 0; ox < outW; ox++) {
      let r = 0, g = 0, b = 0;
      for (const [x, w] of xWeights[ox]) {
        const i = (y * width + x) * 4;
        r += rgba[i] * w; g += rgba[i + 1] * w; b += rgba[i + 2] * w;
      }
      const o = (y * outW + ox) * 3;
      rows[o] = r; rows[o + 1] = g; rows[o + 2] = b;
    }
  }

  // Vertical pass, rounding to whole pixel values like OpenCV's uint8 output.
  const out = new Float32Array(outH * outW * 3);
  for (let oy = 0; oy < outH; oy++) {
    for (let ox = 0; ox < outW; ox++) {
      for (let c = 0; c < 3; c++) {
        let v = 0;
        for (const [y, w] of yWeights[oy]) v += rows[(y * outW + ox) * 3 + c] * w;
        out[(oy * outW + ox) * 3 + c] = Math.min(255, Math.max(0, Math.round(v))) / 255;
      }
    }
  }
  return out;
}

// For each output index, the source indices and the share of each that it covers.
function areaWeights(inSize, outSize) {
  const scale = inSize / outSize;
  const table = [];
  for (let o = 0; o < outSize; o++) {
    if (scale <= 1) {
      // Enlarging: linear interpolation between the two nearest pixels.
      const pos = Math.max(0, (o + 0.5) * scale - 0.5);
      const i0 = Math.min(inSize - 1, Math.floor(pos));
      const i1 = Math.min(inSize - 1, i0 + 1);
      const t = pos - i0;
      table.push(i0 === i1 ? [[i0, 1]] : [[i0, 1 - t], [i1, t]]);
      continue;
    }
    const start = o * scale;
    const end = Math.min(inSize, (o + 1) * scale);
    const entries = [];
    for (let i = Math.floor(start); i < Math.ceil(end); i++) {
      const covered = Math.min(end, i + 1) - Math.max(start, i);
      if (covered > 1e-9) entries.push([i, covered / scale]);
    }
    table.push(entries);
  }
  return table;
}
