"""Load the two Extra Trees models and score one photograph."""
import json
from pathlib import Path

import joblib
import numpy as np

from .features import F12, F20, extract, load_image

MODEL_DIR = Path(__file__).resolve().parents[1] / "model"
LEVELS_PPM = [0, 0.005, 0.01, 0.05, 0.1, 0.5, 1, 5, 10]
MRL_PPM = 0.01


class Screener:
    def __init__(self, model_dir=MODEL_DIR):
        model_dir = Path(model_dir)
        self.meta = json.load(open(model_dir / "meta.json"))
        self.m_mrl = joblib.load(model_dir / "model_mrl.joblib")       # class 1 = above the MRL
        self.m_level = joblib.load(model_dir / "model_level.joblib")   # classes 0-8 = the nine levels
        d = json.load(open(model_dir / "domain.json"))
        self.d_mu, self.d_sd = np.array(d["mean"]), np.array(d["std"])
        self.d_prec = np.array(d["precision"]); self.warn_at, self.reject_at = d["warn_at"], d["reject_at"]

    def distance(self, f):
        z = (np.array([f[k] for k in F12]) - self.d_mu) / self.d_sd
        return float(np.sqrt(z @ self.d_prec @ z))

    def analyse(self, src):
        im = load_image(src)
        f, box, checks = extract(im)
        res = dict(image=im, box=box, checks=checks, features=f)
        if not checks["region_found"]:
            return dict(res, accepted=False, reason="The cuvette could not be located. Photograph it upright and centered between the dark holder arms in the imaging box.")
        if not checks["white_found"]:
            return dict(res, accepted=False, reason="The white wall of the imaging box was not found. Photograph the cuvette inside the imaging box.")
        if not checks["arms_found"]:
            return dict(res, accepted=False, reason="The dark holder arms were not found, so the absorbance cannot be measured.")
        dist = self.distance(f); res["distance"] = dist
        if dist > self.reject_at:
            return dict(res, accepted=False, reason="The color of the liquid is far outside the range of the photographs used to build the model, so it cannot be scored reliably.")
        x = np.array([[f[k] for k in F20]])
        p_over = float(self.m_mrl.predict_proba(x)[0][list(self.m_mrl.classes_).index(1)])
        q = np.zeros(9); q[self.m_level.classes_] = self.m_level.predict_proba(x)[0]
        k = int(np.argmax(q))
        warnings = []
        if dist > self.warn_at:
            warnings.append("The color lies slightly outside the range of the training photographs; treat the result with caution.")
        if (LEVELS_PPM[k] > MRL_PPM) != (p_over > 0.5):
            warnings.append("The MRL decision and the concentration level disagree; the sample is close to a decision boundary. Re-test it.")
        return dict(res, accepted=True, p_over=p_over, above_mrl=p_over > 0.5, level=k, level_ppm=LEVELS_PPM[k], level_probs=q.tolist(), warnings=warnings)
