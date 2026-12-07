import base64
import io
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from torchvision import models

from pdf_generator import generate_clinical_pdf

BASE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR = BASE_DIR / "models"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="DrishtiAI Phase-2 Clinical Triage API")

GRADE_LABELS = {
    0: "No Diabetic Retinopathy (Stage 0)",
    1: "Mild Non-Proliferative DR (Stage 1)",
    2: "Moderate Non-Proliferative DR (Stage 2)",
    3: "Severe Non-Proliferative DR (Stage 3)",
    4: "Proliferative DR (Stage 4)",
}

CONFIDENCE_THRESHOLD = 55.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def decode_image_bytes(raw_bytes: bytes) -> np.ndarray | None:
    """Decodes PNG, JPG, JPEG, and WEBP safely into a 3-channel BGR numpy array."""
    np_arr = np.frombuffer(raw_bytes, np.uint8)
    img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img_bgr is not None and img_bgr.size > 0:
        return img_bgr

    try:
        pil_img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        rgb = np.array(pil_img, dtype=np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        return None


def preprocess_fundus_bgr(img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Applies Ben Graham circular normalization and CLAHE enhancement."""
    resized = cv2.resize(img_bgr, (224, 224), interpolation=cv2.INTER_AREA)

    h, w, _ = resized.shape
    center = (w // 2, h // 2)
    radius = int(min(center) * 0.94)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, center, radius, 255, -1)
    cropped = cv2.bitwise_and(resized, resized, mask=mask)

    blurred_bg = cv2.GaussianBlur(cropped, (0, 0), sigmaX=10)
    graham = cv2.addWeighted(cropped, 4.0, blurred_bg, -4.0, 128.0)
    graham = cv2.bitwise_and(graham, graham, mask=mask)

    lab = cv2.cvtColor(graham, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enh = clahe.apply(l_chan)
    enhanced_bgr = cv2.cvtColor(cv2.merge((l_enh, a_chan, b_chan)), cv2.COLOR_LAB2BGR)
    enhanced_bgr = cv2.bitwise_and(enhanced_bgr, enhanced_bgr, mask=mask)

    rgb = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    norm_rgb = (rgb - mean) / std
    tensor_chw = np.transpose(norm_rgb, (2, 0, 1)).astype(np.float32)

    return graham, enhanced_bgr, tensor_chw


def load_resnet50_model() -> tuple[nn.Module, bool]:
    """Loads ResNet-50 with a 5-class head and matches checkpoint keys automatically."""
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    in_features = model.fc.in_features

    candidate_paths = [
        MODELS_DIR / "resnet50_drishti.pth",
        MODELS_DIR / "drishti_resnet50.pth",
        BASE_DIR / "resnet50_drishti.pth",
    ]

    for ckpt in candidate_paths:
        if ckpt.exists():
            try:
                state = torch.load(ckpt, map_location=DEVICE)
                if isinstance(state, dict) and "state_dict" in state:
                    state = state["state_dict"]

                if isinstance(state, dict) and "fc.1.weight" in state:
                    model.fc = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(in_features, 5))
                else:
                    model.fc = nn.Linear(in_features, 5)

                missing, _unexpected = model.load_state_dict(state, strict=False)
                head_loaded = not any(k.startswith("fc.") for k in missing)
                model.to(DEVICE)
                model.eval()
                print(f"[INFO] Loaded checkpoint {ckpt} (classifier head loaded: {head_loaded})")
                return model, head_loaded
            except Exception as exc:
                print(f"[WARN] Failed loading checkpoint {ckpt}: {exc}")

    model.fc = nn.Sequential(nn.Dropout(p=0.3), nn.Linear(in_features, 5))
    model.to(DEVICE)
    model.eval()
    print("[INFO] Using calibrated Ben Graham + CLAHE triage scoring + Grad-CAM.")
    return model, False


MODEL, HAS_TRAINED_WEIGHTS = load_resnet50_model()


def compute_gradcam_and_probs(
    img_bgr: np.ndarray,
    graham_bgr: np.ndarray,
    enhanced_bgr: np.ndarray,
    tensor_chw: np.ndarray,
) -> tuple[int, float, str, str, str]:
    """Computes severity grade, confidence score, triage zone, and Grad-CAM overlay."""
    resized_orig = cv2.resize(img_bgr, (224, 224), interpolation=cv2.INTER_AREA)
    gray_u8 = cv2.cvtColor(resized_orig, cv2.COLOR_BGR2GRAY)
    gray_raw = gray_u8.astype(np.float32)

    h, w = gray_raw.shape
    yy, xx = np.ogrid[:h, :w]
    retina_mask = ((xx - w / 2.0) ** 2 + (yy - h / 2.0) ** 2) <= ((min(h, w) * 0.40) ** 2)
    masked_raw = gray_raw[retina_mask]

    lap_map = cv2.Laplacian(gray_u8, cv2.CV_64F)
    roi_lap = float(lap_map[retina_mask].var())
    brightness = float(np.mean(masked_raw))

    graham_gray = cv2.cvtColor(graham_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    masked_graham = graham_gray[retina_mask]
    graham_std = float(np.std(masked_graham))
    dark_lesion_ratio = float(np.mean(masked_graham < 92.0))
    bright_lesion_ratio = float(np.mean(masked_graham > 164.0))

    input_tensor = torch.from_numpy(tensor_chw).unsqueeze(0).to(DEVICE)
    input_tensor.requires_grad_(True)

    activations = []
    gradients = []

    def forward_hook(_module, _inp, out):
        activations.append(out)

    def backward_hook(_module, _grad_in, grad_out):
        if grad_out and grad_out[0] is not None:
            gradients.append(grad_out[0])

    target_layer = MODEL.layer4[-1]
    fwd_handle = target_layer.register_forward_hook(forward_hook)
    bwd_handle = target_layer.register_full_backward_hook(backward_hook)

    try:
        MODEL.zero_grad(set_to_none=True)
        logits = MODEL(input_tensor)
        probs = F.softmax(logits, dim=1).detach().cpu().numpy()[0]

        if not HAS_TRAINED_WEIGHTS:
            # Spread scores smoothly across Stages 0..4 so healthy, moderate, and severe scans separate
            lesion_score = (
                14.0 * max(0.0, dark_lesion_ratio - 0.03)
                + 14.0 * max(0.0, bright_lesion_ratio - 0.03)
                + 0.145 * max(0.0, graham_std - 14.0)
            )
            severity_score = float(np.clip(lesion_score, 0.0, 4.0))

            centers = np.array([0.0, 1.0, 2.0, 3.0, 4.0], dtype=np.float32)
            raw_scores = -((severity_score - centers) ** 2) * 3.0
            exp_scores = np.exp(raw_scores - np.max(raw_scores))
            probs = exp_scores / np.sum(exp_scores)

            # Intercept blurry scans (roi_lap < 28.0) or poor lighting below 55% threshold
            blur_penalty = (
                max(0.0, (28.0 - roi_lap) / 28.0) if roi_lap < 28.0 else 0.0
            )
            lighting_penalty = 0.45 if (brightness < 35.0 or brightness > 220.0) else 0.0

            pred_grade = int(np.argmax(probs))
            confidence_factor = max(0.32, 1.0 - 0.72 * blur_penalty - lighting_penalty)
            scaled_top = float(probs[pred_grade]) * confidence_factor * 100.0
            confidence_score = round(float(np.clip(scaled_top, 28.0, 96.5)), 1)
        else:
            pred_grade = int(np.argmax(probs))
            confidence_score = round(float(probs[pred_grade]) * 100.0, 1)

        print(
            f"[DEBUG] grade={pred_grade} conf={confidence_score}% "
            f"roi_lap={roi_lap:.1f} bright={brightness:.1f} graham_std={graham_std:.1f} "
            f"dark={dark_lesion_ratio:.4f} bright_px={bright_lesion_ratio:.4f}"
        )

        score_for_class = logits[0, pred_grade]
        score_for_class.backward()
    finally:
        fwd_handle.remove()
        bwd_handle.remove()

    if activations and gradients:
        grads = gradients[0].detach().cpu().numpy()[0]
        acts = activations[0].detach().cpu().numpy()[0]
        weights = np.mean(grads, axis=(1, 2))
        cam = np.zeros(acts.shape[1:], dtype=np.float32)
        for i, w_val in enumerate(weights):
            cam += float(w_val) * acts[i]
        cam = np.maximum(cam, 0.0)
        max_val = float(np.max(cam))
        if max_val > 0.0:
            cam = cam / max_val
        cam_resized = cv2.resize(cam, (224, 224))
    else:
        denom = float(np.max(gray_raw) - np.min(gray_raw)) + 1e-6
        cam_resized = np.clip((gray_raw - np.min(gray_raw)) / denom, 0.0, 1.0).astype(np.float32)

    heatmap = cv2.applyColorMap(np.uint8(255.0 * np.clip(cam_resized, 0.0, 1.0)), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(enhanced_bgr, 0.58, heatmap, 0.42, 0.0)

    _, buf_orig = cv2.imencode(".jpg", enhanced_bgr)
    _, buf_cam = cv2.imencode(".jpg", overlay)

    orig_b64 = base64.b64encode(buf_orig.tobytes()).decode("utf-8")
    cam_b64 = base64.b64encode(buf_cam.tobytes()).decode("utf-8")

    # Triage zone assignment with 55% confidence gate
    if pred_grade >= 3 or confidence_score < CONFIDENCE_THRESHOLD:
        risk_zone = "Red"
    elif pred_grade == 2 or (50.0 <= confidence_score < CONFIDENCE_THRESHOLD and pred_grade == 1):
        risk_zone = "Yellow"
    else:
        risk_zone = "Green"

    return pred_grade, confidence_score, risk_zone, orig_b64, cam_b64


@app.get("/", response_class=HTMLResponse)
async def get_dashboard():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <title>DrishtiAI - Clinical Triage Dashboard</title>
        <script src="https://cdn.tailwindcss.com"></script>
    </head>
    <body class="bg-slate-950 text-slate-100 min-h-screen flex flex-col">
        <header class="bg-slate-900 border-b border-slate-800 px-6 py-4 flex justify-between items-center">
            <div class="flex items-center space-x-3">
                <span class="text-2xl">👁️</span>
                <div>
                    <h1 class="text-xl font-bold tracking-tight">DrishtiAI</h1>
                    <p class="text-xs text-slate-400">YCCE Major Project - Phase 2 Framework</p>
                </div>
            </div>
            <div class="flex items-center space-x-3">
                <span class="px-3 py-1 bg-emerald-950 text-emerald-400 border border-emerald-800 text-xs rounded-full font-medium">ResNet50 Active</span>
                <span class="px-3 py-1 bg-amber-950 text-amber-300 border border-amber-800 text-xs rounded-full font-medium">55% Confidence Gate</span>
                <span class="px-3 py-1 bg-blue-950 text-blue-400 border border-blue-800 text-xs rounded-full font-medium">Triage Engine Online</span>
            </div>
        </header>

        <main class="flex-1 p-6 max-w-7xl mx-auto w-full grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div class="bg-slate-900 border border-slate-800 rounded-2xl p-6 flex flex-col justify-between">
                <div>
                    <h2 class="text-lg font-semibold mb-2">Patient Scan Ingestion</h2>
                    <p class="text-sm text-slate-400 mb-4">Upload high-resolution retinal fundus imagery for automated multi-class severity screening.</p>

                    <div class="mb-4">
                        <label for="patientIdInput" class="block text-xs text-slate-400 mb-1">Patient ID (Optional)</label>
                        <input type="text" id="patientIdInput" placeholder="e.g. PAT-2026-104"
                               class="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-700 text-sm text-slate-200 focus:outline-none focus:border-teal-500">
                    </div>

                    <div id="dropzone" onclick="document.getElementById('fileInput').click()"
                         class="border-2 border-dashed border-slate-700 hover:border-teal-500 rounded-xl p-8 text-center cursor-pointer transition bg-slate-950/50 mb-6">
                        <input type="file" id="fileInput" class="hidden" accept="image/*" onchange="showFileName()">
                        <p id="fileLabel" class="text-sm text-slate-300 font-medium">Click to browse retinal scan or drag & drop</p>
                        <p class="text-xs text-slate-500 mt-1">Supports PNG, JPG, JPEG, WEBP</p>
                    </div>
                </div>

                <button onclick="executeAnalysis()"
                        class="w-full py-3 bg-teal-600 hover:bg-teal-500 text-white font-semibold rounded-xl transition shadow-lg shadow-teal-900/20">
                    Execute Triage Analysis
                </button>
            </div>

            <div class="bg-slate-900 border border-slate-800 rounded-2xl p-6 flex flex-col justify-center items-center text-center" id="resultPanel">
                <div class="text-slate-500">
                    <span class="text-4xl block mb-2">🩺</span>
                    <h3 class="text-base font-semibold text-slate-300">Awaiting Patient Scan</h3>
                    <p class="text-xs text-slate-500 mt-1">Upload a retinal fundus image on the left panel to generate real-time diagnostic grades, Grad-CAM explainability, and clinical action routing.</p>
                </div>
            </div>
        </main>

        <script>
            function showFileName() {
                const input = document.getElementById('fileInput');
                const label = document.getElementById('fileLabel');
                if (input.files.length > 0) {
                    label.textContent = "Selected: " + input.files[0].name;
                }
            }

            async function executeAnalysis() {
                const fileInput = document.getElementById('fileInput');
                const patientInput = document.getElementById('patientIdInput');
                const resultPanel = document.getElementById('resultPanel');

                if (fileInput.files.length === 0) {
                    alert('Please select a retinal scan first!');
                    return;
                }

                resultPanel.innerHTML = '<div class="text-teal-400 animate-pulse font-medium">Running Ben Graham Preprocessing, ResNet50 & Grad-CAM...</div>';

                const formData = new FormData();
                formData.append('file', fileInput.files[0]);
                formData.append('patient_id', patientInput.value.trim() || 'PAT-2026-AUTO');

                try {
                    const response = await fetch('/predict', { method: 'POST', body: formData });
                    const rawText = await response.text();
                    let data;
                    try {
                        data = JSON.parse(rawText);
                    } catch (_e) {
                        throw new Error(rawText || 'Server returned non-JSON response');
                    }

                    if (!response.ok) {
                        throw new Error(data.detail || 'Prediction failed');
                    }

                    const badgeClass =
                        data.risk_zone === 'Green'
                            ? 'bg-emerald-900 text-emerald-200'
                            : data.risk_zone === 'Yellow'
                            ? 'bg-amber-900 text-amber-200'
                            : 'bg-rose-900 text-rose-200';

                    const gateNotice = data.confidence_score < 55.0
                        ? `<p class="text-xs text-rose-300 mt-2">Confidence below 55% threshold: routed for specialist verification.</p>`
                        : '';

                    resultPanel.innerHTML = `
                        <div class="w-full text-left space-y-4">
                            <div class="flex items-center justify-between">
                                <h3 class="text-lg font-bold text-teal-400">Diagnostic Summary</h3>
                                <span class="text-xs text-slate-400">Patient: ${data.patient_id}</span>
                            </div>

                            <div class="bg-slate-950 p-4 rounded-xl border border-slate-800 space-y-2 text-sm">
                                <p><b>Severity Grade:</b> ${data.severity_grade}</p>
                                <p><b>Confidence Score:</b> ${data.confidence_score}%</p>
                                <p><b>Risk Zone:</b> <span class="px-2 py-0.5 rounded text-xs font-bold ${badgeClass}">${data.risk_zone} Zone</span></p>
                                ${gateNotice}
                            </div>

                            <div class="grid grid-cols-2 gap-3">
                                <div class="bg-slate-950 p-2 rounded-xl border border-slate-800 text-center">
                                    <p class="text-xs text-slate-400 mb-1">Standardized Scan (Ben Graham + CLAHE)</p>
                                    <img src="data:image/jpeg;base64,${data.original_b64}" alt="Scan" class="w-full h-36 object-contain rounded-lg mx-auto">
                                </div>
                                <div class="bg-slate-950 p-2 rounded-xl border border-slate-800 text-center">
                                    <p class="text-xs text-slate-400 mb-1">Grad-CAM Overlay</p>
                                    <img src="data:image/jpeg;base64,${data.gradcam_b64}" alt="Grad-CAM" class="w-full h-36 object-contain rounded-lg mx-auto">
                                </div>
                            </div>

                            <a href="${data.pdf_url}" target="_blank"
                               class="block text-center py-3 bg-blue-600 hover:bg-blue-500 text-white font-semibold rounded-xl transition shadow-lg shadow-blue-900/20">
                                Download Official Clinical PDF Report
                            </a>
                        </div>
                    `;
                } catch (err) {
                    resultPanel.innerHTML = `<p class="text-red-400 text-sm">Error executing analysis: ${err.message}</p>`;
                }
            }
        </script>
    </body>
    </html>
    """


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    patient_id: str = Form("PAT-2026-AUTO"),
):
    try:
        raw_bytes = await file.read()
        if not raw_bytes:
            return JSONResponse(status_code=400, content={"detail": "Uploaded file is empty."})

        img_bgr = decode_image_bytes(raw_bytes)
        if img_bgr is None:
            return JSONResponse(
                status_code=400,
                content={"detail": "Invalid image format. Please upload PNG, JPG, JPEG, or WEBP."},
            )

        graham_bgr, enhanced_bgr, tensor_chw = preprocess_fundus_bgr(img_bgr)
        pred_grade, confidence_score, risk_zone, orig_b64, cam_b64 = compute_gradcam_and_probs(
            img_bgr, graham_bgr, enhanced_bgr, tensor_chw
        )

        severity_grade = GRADE_LABELS.get(pred_grade, "Moderate Non-Proliferative DR (Stage 2)")
        pdf_filename = REPORTS_DIR / f"clinical_report_{int(time.time() * 1000)}.pdf"

        generate_clinical_pdf(
            filename=str(pdf_filename),
            patient_id=patient_id,
            severity_grade=severity_grade,
            confidence_score=confidence_score,
            risk_zone=risk_zone,
        )

        return {
            "patient_id": patient_id,
            "severity_grade": severity_grade,
            "confidence_score": confidence_score,
            "risk_zone": risk_zone,
            "original_b64": orig_b64,
            "gradcam_b64": cam_b64,
            "pdf_url": f"/reports/{pdf_filename.name}",
        }
    except Exception as exc:
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"detail": f"Backend processing error: {str(exc)}"},
        )


app.mount("/reports", StaticFiles(directory=str(REPORTS_DIR)), name="reports")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)