"""AgNP–omethoate smartphone screening — web app (Gradio), version 1.0."""
import gradio as gr
import numpy as np
from PIL import ImageDraw
from pathlib import Path

from agnp import __version__
from agnp.predict import Screener, LEVELS_PPM

S = Screener()

# Hugging Face's free tier runs Gradio Spaces on ZeroGPU hardware, which refuses to start unless at least one function is
# marked with @spaces.GPU. The model needs no GPU: all analysis runs on the CPU, and this marker function is never called,
# so visitors' GPU quota is not used.
try:
    import spaces

    @spaces.GPU
    def _zerogpu_marker():
        return None
except ImportError:  # running locally, without the Hugging Face "spaces" package
    pass
EXAMPLES = sorted(str(p) for p in (Path(__file__).parent / "examples").glob("*.jpg"))
fmt = lambda p: ("0" if p == 0 else f"{p:g}") + " ppm"


def run(img_path):
    if not img_path:
        return None, "Upload a photograph first.", ""
    r = S.analyse(img_path)
    im = r["image"].copy(); d = ImageDraw.Draw(im); x0, y0, x1, y1 = r["box"]
    for w in range(4):
        d.rectangle([x0 - w, y0 - w, x1 + w, y1 + w], outline=(255, 200, 0))
    im.thumbnail((700, 700))
    if not r["accepted"]:
        return im, f"### Photograph not accepted\n{r['reason']}", ""
    verdict = "ABOVE the MRL (> 0.01 ppm)" if r["above_mrl"] else "AT OR BELOW the MRL (≤ 0.01 ppm)"
    conf = r["p_over"] if r["above_mrl"] else 1 - r["p_over"]
    md = (f"### MRL screening: **{verdict}**\nModel probability: {conf * 100:.0f}%\n\n"
          f"### Estimated concentration level: **{fmt(r['level_ppm'])}**\n")
    top = [k for k in np.argsort(r["level_probs"])[::-1][:3] if r["level_probs"][k] >= 0.01]
    md += "Most probable levels: " + ", ".join(f"{fmt(LEVELS_PPM[k])} ({r['level_probs'][k] * 100:.0f}%)" for k in top) + "\n"
    if r["warnings"]:
        md += "\n**Note:** " + " ".join(r["warnings"]) + "\n"
    md += ("\n*Screening result only. Samples above the MRL should be confirmed by a laboratory method. "
           "In the paper's validation, the level was exact for 51% of samples and within one level for 88%.*")
    return im, md, ""


with gr.Blocks(title="AgNP–omethoate smartphone screening") as demo:
    gr.Markdown(f"# AgNP–omethoate smartphone screening (v{__version__})\n"
                "Upload a photograph of a reacted AgNP cuvette taken in the imaging box. The app finds the liquid between the holder arms, "
                "computes 12 color and 8 absorbance features, and returns the decision against the maximum residue limit (MRL, 0.01 ppm) "
                "and an estimated concentration level (0–10 ppm).")
    with gr.Row():
        inp = gr.Image(type="filepath", label="Cuvette photograph")
        out_img = gr.Image(label="Measuring region (yellow)")
    btn = gr.Button("Analyze", variant="primary")
    out_md = gr.Markdown(); _hidden = gr.Markdown(visible=False)
    btn.click(run, inp, [out_img, out_md, _hidden])
    if EXAMPLES:
        gr.Examples(EXAMPLES, inp, label="Example photographs (from the training set; their confidence is optimistic)")
    gr.Markdown("Validated on 84 cuvettes with every test cuvette unseen during training: MRL decision 96.1% correct (sensitivity 96.1%, "
                "specificity 96.0%, AUC 0.990); exact level 51.2%, within one level 88.1%. Trained on one AgNP batch with one smartphone "
                "(Samsung Galaxy S21) and one imaging box; check each new reagent batch with standards before use.")

if __name__ == "__main__":
    demo.launch(ssr_mode=False)
