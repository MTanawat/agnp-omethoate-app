"""Build app v1.0 from the paper's data: features of the 84 November photographs with the app's own code,
verification against the paper's feature tables and cross-validation, final models, domain check, examples.
Run from the repository root: python -I tools/build_v1.py <food folder>"""
import sys, json, glob, shutil, numpy as np, pandas as pd
from pathlib import Path
ROOTAPP = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOTAPP))
from agnp.features import load_image, extract, F12, OD8, F20
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedGroupKFold
import sklearn, joblib, PIL
FOOD = Path(sys.argv[1]); COMB = FOOD / "combined_24-07-2026_08-11-2026"; PHY = COMB / "final_combined/perclass/physical"; NW = PHY / "nov_report_nowb"
log = []; P = lambda *a: (print(*a, flush=True), log.append(" ".join(map(str, a))))

# rows in the paper's order (nov_main_nowb.py)
C = pd.read_csv(COMB / "leakfree_eval_code/combined_features.csv")
M = pd.read_csv(COMB / "manifest.csv"); M["b"] = np.where(M.batch.astype(str).str.startswith("2026-07"), "Jul", "Nov"); M["fname"] = M["file"].astype(str).map(lambda s: Path(s).name)
C = C.merge(M[["b", "original_id", "fname"]], left_on=["batch", "image"], right_on=["b", "original_id"], how="left")
C = C[C.batch == "Nov"].reset_index(drop=True); assert len(C) == 84
L = list("ABCDEFGHI"); y = np.array([L.index(c) for c in C["class"]]); yb = (y > 2).astype(int); g = C.g60.to_numpy(); st = C["class"].to_numpy()
paths = [glob.glob(str(COMB / "*" / fn))[0] for fn in C.fname]

# 1. features with the app's code
rows, checks = [], []
for p in paths:
    f, box, ck = extract(load_image(p)); rows.append(f); checks.append(ck)
X = pd.DataFrame(rows)[F20]; X.insert(0, "fname", C.fname.values); X.to_csv(ROOTAPP / "tools/training_features.csv", index=False)
P("photos:", len(X), "| all checks passed:", all(all(c.values()) for c in checks))
ref12 = pd.read_csv(NW / "nowb_raw12.csv").set_index("fname").loc[C.fname, F12].to_numpy()
ref8 = pd.concat([pd.read_csv(f) for f in glob.glob(str(PHY / "physical_part*.csv"))]).set_index("file").loc[C.fname, OD8].to_numpy()
P("max |diff| 12 color vs nowb_raw12.csv:", float(np.abs(X[F12].to_numpy() - ref12).max()))
P("max |diff| 8 absorbance vs physical_part*.csv:", float(np.abs(X[OD8].to_numpy() - ref8).max()))

# 2. one seed of the paper's cross-validation
X20 = X[F20].to_numpy(float); et = lambda: make_pipeline(StandardScaler(), ExtraTreesClassifier(400, random_state=0, n_jobs=1))
R0 = json.load(open(NW / "results/run_s0.json")); P9 = np.zeros((84, 9)); PO = np.zeros(84)
for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X20, st, g):
    m = et().fit(X20[tr], y[tr]); Q = np.zeros((len(te), 9)); Q[:, m.classes_] = m.predict_proba(X20[te]); P9[te] = Q
    mb = et().fit(X20[tr], yb[tr]); PO[te] = mb.predict_proba(X20[te])[:, 1]
P("seed 0 vs run_s0.json: max |diff| level probs", float(np.abs(P9 - np.array(R0["sel_P9"])).max()), "| MRL probs", float(np.abs(PO - np.array(R0["sel_PO"])).max()))
P("seed 0 exact", round((P9.argmax(1) == y).mean() * 100, 1), "| MRL", round(((PO > 0.5) == yb).mean() * 100, 1))

# 3. final models on all 84
MD = ROOTAPP / "model"; MD.mkdir(exist_ok=True)
mL = et().fit(X20, y); mM = et().fit(X20, yb)
joblib.dump(mL, MD / "model_level.joblib", compress=3); joblib.dump(mM, MD / "model_mrl.joblib", compress=3)
# domain check on the 12 color features
Z = X[F12].to_numpy(float); mu, sd = Z.mean(0), Z.std(0, ddof=1); Zs = (Z - mu) / sd; prec = np.linalg.pinv(np.cov(Zs.T))
dist = np.sqrt(np.einsum("ij,jk,ik->i", Zs, prec, Zs)); tmax = float(dist.max())
json.dump(dict(features=F12, mean=mu.tolist(), std=sd.tolist(), precision=prec.tolist(), n_train=84, train_distance_max=tmax, warn_at=1.05 * tmax, reject_at=1.70 * tmax), open(MD / "domain.json", "w"), indent=1)
P("domain: training max distance", round(tmax, 2), "warn_at", round(1.05 * tmax, 2), "reject_at", round(1.70 * tmax, 2))
json.dump(dict(version="1.0.0", features=F20, levels_ppm=[0, 0.005, 0.01, 0.05, 0.1, 0.5, 1, 5, 10], mrl_ppm=0.01,
               model="StandardScaler + ExtraTreesClassifier(n_estimators=400, random_state=0), one model per task",
               training="84 photographs of 84 cuvettes (November 2026 batch), the dataset of the paper",
               versions=dict(sklearn=sklearn.__version__, numpy=np.__version__, pillow=PIL.__version__, joblib=joblib.__version__),
               paper_results=dict(mrl_accuracy=96.1, sensitivity=96.1, specificity=96.0, auc=0.990, exact_level=51.2, within_one_level=88.1, three_bands=87.1, lod_ppm=0.082)),
          open(MD / "meta.json", "w"), indent=1)

# 4. app output = model output; domain acceptance and rejection
from agnp.predict import Screener
S = Screener(MD); dmax = 0
for i in range(0, 84, 9):
    r = S.analyse(paths[i]); dmax = max(dmax, abs(r["p_over"] - mM.predict_proba(X20[i:i + 1])[0, 1]), np.abs(np.array(r["level_probs"]) - mL.predict_proba(X20[i:i + 1])[0]).max())
P("app vs model probabilities, max |diff| on 10 photos:", float(dmax))
acc = [S.analyse(p)["accepted"] for p in paths]; P("training photos accepted:", sum(acc), "of", len(acc))
jul = M[M.b == "Jul"].fname.tolist(); ja = [S.analyse(glob.glob(str(COMB / "*" / fn))[0]) for fn in jul]
P("July photos (other batch): accepted", sum(r["accepted"] for r in ja), "of", len(ja), "| with warning", sum(bool(r.get("warnings")) and r["accepted"] for r in ja))
from PIL import Image
rng = np.random.default_rng(0); synth = {"noise": rng.integers(0, 256, (1512, 2016, 3)), "black": np.zeros((1512, 2016, 3)), "white": np.full((1512, 2016, 3), 255), "gray": np.full((1512, 2016, 3), 128)}
for k, a in synth.items():
    r = S.analyse(Image.fromarray(a.astype(np.uint8))); P("synthetic", k, "accepted" if r["accepted"] else "rejected")

# 5. examples: one November photo per level (training photos)
EX = ROOTAPP / "examples"; EX.mkdir(exist_ok=True); lv = ["0", "0.005", "0.01", "0.05", "0.1", "0.5", "1", "5", "10"]
for k in range(9):
    i = int(np.where(y == k)[0][0]); shutil.copy(paths[i], EX / f"{k + 1}_{lv[k]}ppm_{Path(paths[i]).stem}.jpg")
(ROOTAPP / "tools/build_v1_log.txt").write_text("\n".join(log) + "\n"); P("done")
