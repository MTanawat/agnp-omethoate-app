# Publishing app v1.0 (do these in order)

Everything in this folder is ready. The app was tested locally with the pinned versions (Linux, Python 3.13) and returns
the expected results on the example photographs. Three placeholders are filled in after steps 1, 3 and 4:
`GITHUB_USER` (README.md, CITATION.cff, docs/index.html), `SPACE_URL` (docs/index.html) and `ZENODO_DOI` (docs/index.html).

## 1. GitHub repository (≈5 min)
1. Sign in at github.com (create an account if needed). The account name becomes part of the permanent link, so choose it once.
2. New repository → name `agnp-omethoate-app` → **Public** → no README/licence (we have them) → Create.
3. In Terminal on the Mac:
   ```
   cd ~/Downloads/food/agnp-omethoate-app
   git init -b main
   git add .
   git commit -m "AgNP-omethoate screening app v1.0.0"
   git remote add origin https://github.com/<GITHUB_USER>/agnp-omethoate-app.git
   git push -u origin main
   ```
   (GitHub asks for a login; use a personal access token as the password, or install GitHub Desktop.)
4. Repository → Settings → Pages → Source: "Deploy from a branch" → Branch `main`, folder `/docs` → Save.
   After ~1 min the landing page is at `https://<GITHUB_USER>.github.io/agnp-omethoate-app`.

## 2. Zenodo (≈3 min) — before making the release
1. zenodo.org → Log in with GitHub → top-right menu → GitHub → switch **on** `agnp-omethoate-app`.

## 3. Hugging Face Space (≈5 min)
1. Sign in at huggingface.co → New → Space → name `agnp-omethoate-screening` → SDK **Gradio** → hardware "CPU basic (free)" → **Public** → Create.
2. Space → Files → "Add file" → "Upload files" → drag in everything from this folder **except** `tools/training_features.csv`
   if you prefer (it is fine to include) — keep the folder structure (`agnp/`, `model/`, `examples/`, `app.py`, `requirements.txt`, `README.md`).
   The web upload handles the binary files (photos, models) automatically.
3. Wait for "Running" (first build ≈3–5 min). Try an example photograph.
   Space URL: `https://huggingface.co/spaces/<HF_USER>/agnp-omethoate-screening`.

## 4. Release v1.0.0 → DOI
1. GitHub repository → Releases → "Create a new release" → tag `v1.0.0` → title "v1.0.0" → Publish.
2. Zenodo creates the record within a few minutes (Zenodo → Upload → it appears). Open it and copy the **concept DOI**
   ("Cite all versions"), not the version DOI.

## 5. Fill the placeholders (send me the three values and I'll do it)
- GitHub user name, Space URL, Zenodo concept DOI → update `README.md`, `CITATION.cff`, `docs/index.html`, then
  `git commit -am "Links" && git push` (the landing page updates itself; no new release is needed).

## 6. The paper
Suggested sentence for the end of the practical-use paragraph in 3.6:
"A demonstration application (version 1.0 was used in this study) is available at https://<GITHUB_USER>.github.io/agnp-omethoate-app,
and its code and trained models are archived at https://doi.org/<concept DOI>."

## Before going public — check
- Double-blind review: GitHub/Hugging Face account names identify you. If the journal is double-blind, use the links only
  after acceptance, or give them to the editor as "available on request".
- The data are unpublished; the advisor should agree that the photographs and models can be public.
