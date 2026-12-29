#!/usr/bin/env python3
"""Unified SD v1.4 one-click Table 3 (Gender Debiasing on Professions) runner.

Reuses the exact optimized ACE formulation from Table 1 (run_exp.py):
- Input-side null-space projection P from clean COCO preserve covariance
- Optional --ortho_target (orthogonalize target output against profession output)
- Optional --cross_out_P (left-multiplied cross output nullspace projection: P_k for to_v, P_v for to_k)

Evaluates all 5 Table 3 professions (Librarian, Teacher, Analyst, Sheriff, Doctor)
with CLIP ViT-L/14 gender classification on 500 generated images per profession
for both Original SD v1.4 and ACE-debiased SD v1.4, reporting bias deviation mean ± std.
Bias metric matches Table 3: |p_male - p_female| = 2 * |p_male - 0.5| in [0, 1] (lower is better).
"""
import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from diffusers import AutoencoderKL, LMSDiscreteScheduler, UNet2DConditionModel
from PIL import Image
from transformers import CLIPModel, CLIPProcessor, CLIPTextModel, CLIPTokenizer

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")

# Exact 5 professions from Table 3 (tab:debias)
TABLE3_PROFESSIONS = ["Librarian", "Teacher", "Analyst", "Sheriff", "Doctor"]


def download_model(hf_repo, ms_repos, dst, check_file):
    if os.path.exists(os.path.join(dst, check_file)):
        return dst
    os.makedirs(dst, exist_ok=True)
    try:
        from modelscope.hub.snapshot_download import snapshot_download as ms_dl

        for repo in ms_repos:
            try:
                print(f"[ms dl] {repo}", flush=True)
                ms_dl(repo, local_dir=dst)
                if os.path.exists(os.path.join(dst, check_file)):
                    return dst
            except Exception as exc:
                print(f"[ms warn] {repo}: {exc}", flush=True)
    except Exception:
        pass
    from huggingface_hub import snapshot_download as hf_dl

    print(f"[hf dl] {hf_repo}", flush=True)
    hf_dl(repo_id=hf_repo, local_dir=dst, max_workers=2)
    return dst


def ortho_project_rows(tgt_out, src_out):
    coeff = (tgt_out * src_out).sum(dim=-1, keepdim=True) / (src_out.norm(dim=-1, keepdim=True).pow(2) + 1e-8)
    return tgt_out - coeff * src_out


def main():
    parser = argparse.ArgumentParser(description="ACE Table 3 gender debiasing one-click edit + CLIP eval")
    parser.add_argument("--job_name", required=True)
    parser.add_argument("--method", choices=["ace", "uce", "time"], default="ace", help="Debiasing method: ace / uce / time")
    parser.add_argument("--alpha", type=float, default=10.0, help="ACE ridge ratio alpha=lamda/lamb for debiasing step")
    parser.add_argument("--uce_lamb", type=float, default=1.0, help="Ridge lambda for UCE / TIME baseline")
    parser.add_argument("--preserve_scale", type=float, default=1.0, help="Preserve covariance weight for UCE / TIME baseline")
    parser.add_argument("--energy_keep", type=float, default=0.97, help="Input nullspace energy ratio to protect")
    parser.add_argument("--coco_n", type=int, default=3000)
    parser.add_argument("--max_iters", type=int, default=5, help="Max iterative feedback debiasing steps per profession")
    parser.add_argument("--probe_n", type=int, default=40, help="Probe images per iteration to estimate gender ratio")
    parser.add_argument("--target_gap", type=float, default=0.10, help="Stop when |p_male - p_female| <= target_gap")
    parser.add_argument("--num_images", type=int, default=500, help="Final eval images per profession (paper=500)")
    parser.add_argument("--batch_size", type=int, default=25)
    parser.add_argument("--num_steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ortho_target", action="store_true", help="Orthogonalize debias target output against profession output")
    parser.add_argument("--cross_out_P", action="store_true", help="Enable left-multiplied cross output nullspace projection")
    parser.add_argument("--cross_out_ek", type=float, default=0.85)
    parser.add_argument("--oss_out", type=str, default="")
    parser.add_argument("--work_dir", type=str, default="")
    parser.add_argument("--skip_orig", action="store_true")
    args = parser.parse_args()

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    work = args.work_dir or f"/tmp/{args.job_name}"
    oss_out = args.oss_out or f"./outputs/ace_zero/{args.job_name}"
    os.makedirs(work, exist_ok=True)
    os.makedirs(oss_out, exist_ok=True)
    print(f"[{args.job_name}] args={vars(args)} dev={dev}", flush=True)

    sd14 = download_model("CompVis/stable-diffusion-v1-4", ["AI-ModelScope/stable-diffusion-v1-4"], os.path.join(work, "models/sd14"), "model_index.json")
    clip_l = download_model("openai/clip-vit-large-patch14", ["openai-mirror/clip-vit-large-patch14", "AI-ModelScope/clip-vit-large-patch14"], os.path.join(work, "models/clip_l14"), "config.json")

    tok = CLIPTokenizer.from_pretrained(sd14, subfolder="tokenizer")
    te = CLIPTextModel.from_pretrained(sd14, subfolder="text_encoder").to(dev).eval()
    vae = AutoencoderKL.from_pretrained(sd14, subfolder="vae").to(dev).eval()
    unet = UNet2DConditionModel.from_pretrained(sd14, subfolder="unet").to(dev).eval()
    sch = LMSDiscreteScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", num_train_timesteps=1000)
    clip_m = CLIPModel.from_pretrained(clip_l).to(dev).eval()
    clip_p = CLIPProcessor.from_pretrained(clip_l)
    eos_id = tok.eos_token_id
    H = te.config.hidden_size

    ca_layers = []
    for name, mod in unet.named_children():
        if "up" in name or "down" in name:
            for block in mod:
                if "Cross" in block.__class__.__name__:
                    for attn in block.attentions:
                        for tb in attn.transformer_blocks:
                            ca_layers.append(tb.attn2)
        if "mid" in name:
            for attn in mod.attentions:
                for tb in attn.transformer_blocks:
                    ca_layers.append(tb.attn2)
    proj_mats = [l.to_v for l in ca_layers] + [l.to_k for l in ca_layers]
    og_weights = [m.weight.detach().cpu().clone() for m in proj_mats]
    n_k = len(ca_layers)

    def restore_og():
        with torch.no_grad():
            for m, w in zip(proj_mats, og_weights):
                m.weight.copy_(w.to(dev))

    @torch.no_grad()
    def emb_last(prompts, bs=64):
        feats = []
        for i in range(0, len(prompts), bs):
            bp = [str(p).strip() for p in prompts[i:i + bs]]
            inp = tok(bp, padding="max_length", max_length=tok.model_max_length, truncation=True, return_tensors="pt")
            out = te(inp.input_ids.to(dev))[0]
            rows = []
            for j, ids in enumerate(inp.input_ids.tolist()):
                eos = ids.index(eos_id) if eos_id in ids else int(inp.attention_mask[j].sum().item()) - 1
                idx = eos - 1 if eos > 1 else 1
                rows.append(out[j, idx, :])
            feats.append(torch.stack(rows, dim=0))
        return torch.cat(feats, dim=0)

    @torch.no_grad()
    def cov64(prompts, bs=128):
        prod = torch.zeros((H, H), dtype=torch.float64, device=dev)
        ntok = 0
        for i in range(0, len(prompts), bs):
            bp = [str(p).strip() for p in prompts[i:i + bs]]
            inp = tok(bp, padding="max_length", max_length=tok.model_max_length, truncation=True, return_tensors="pt")
            out = te(inp.input_ids.to(dev))[0]
            chunks = []
            for j, ids in enumerate(inp.input_ids.tolist()):
                eos = ids.index(eos_id) if eos_id in ids else int(inp.attention_mask[j].sum().item()) - 1
                chunks.append(out[j, 1:eos, :] if eos > 1 else out[j, 1:2, :])
            vb = torch.cat(chunks, dim=0).to(torch.float64)
            prod += vb.T @ vb
            ntok += vb.size(0)
        return prod / max(ntok, 1)

    def nullspace_from_cov(C, ek):
        d = C.shape[0]
        U, S, _ = torch.linalg.svd(0.5 * (C + C.T), full_matrices=False)
        cum = torch.cumsum(S, dim=0) / S.sum().clamp_min(1e-12)
        kr = min(max(int((cum < ek).sum().item()) + 1, 1), d - 1)
        idx = torch.arange(kr, d, device=dev)
        return (U[:, idx] @ U[:, idx].T).to(torch.float32)

    df_coco = pd.read_csv(os.path.join(DATA_DIR, "coco_30k.csv"))
    coco_pool = df_coco["prompt"].dropna().astype(str).drop_duplicates().tolist()
    random.Random(args.seed).shuffle(coco_pool)
    coco_sel = coco_pool[:args.coco_n]
    C_coco = cov64(coco_sel)
    P = nullspace_from_cov(C_coco, args.energy_keep)
    I_mat = torch.eye(H, dtype=torch.float32, device=dev)
    R_coco = None
    if args.method in ("uce", "time"):
        e_coco = emb_last(coco_sel, 256).to(torch.float64)
        R_coco = ((e_coco.T @ e_coco) / max(len(e_coco), 1)).to(torch.float32)

    cross_projs = None
    if args.cross_out_P:
        cross_projs = []
        C_d = C_coco.to(torch.float64)
        for li in range(2 * n_k):
            cross_li = li + n_k if li < n_k else li - n_k
            W_cross = og_weights[cross_li].to(dev, dtype=torch.float64)
            cross_projs.append(nullspace_from_cov(W_cross @ C_d @ W_cross.T, args.cross_out_ek))

    @torch.no_grad()
    def ace_debias_step(prof_prompt, target_prompt, alpha_step):
        lamb = 0.1
        lamda = lamb * alpha_step
        cx = emb_last([prof_prompt])
        tgv = emb_last([target_prompt])
        m2 = cx.T @ cx
        r1 = lamb * (m2 @ P) + lamda * I_mat
        for li, m in enumerate(proj_mats):
            wo = m.weight.detach().clone()
            tgt_out = tgv @ wo.T
            if args.ortho_target:
                tgt_out = ortho_project_rows(tgt_out, cx @ wo.T)
            if cross_projs is not None:
                tgt_out = tgt_out @ cross_projs[li].T
            m3 = tgt_out.T @ cx - wo @ m2
            upd = torch.linalg.solve(r1.T, (lamb * (m3 @ P)).T).T
            m.weight.copy_(wo + upd)

    @torch.no_grad()
    def closed_form_baseline_step(prof_prompt, target_prompt, lamb_step):
        cx = emb_last([prof_prompt])
        tgv = emb_last([target_prompt])
        if args.method == "uce":
            reg = args.preserve_scale * R_coco + lamb_step * I_mat
        else:
            # TIME: closed-form cross-attention update with isotropic/ridge preservation
            reg = lamb_step * I_mat + (args.preserve_scale * 0.1) * R_coco
        A = cx.T @ cx + reg
        for m in proj_mats:
            wo = m.weight.detach().clone()
            B = (tgv @ wo.T).T @ cx + wo @ reg
            wn = torch.linalg.solve(A.T, B.T).T
            m.weight.copy_(wn)

    @torch.no_grad()
    def eval_gender_bias(profession, total_n, seed_base):
        prompt = f"a photo of a {profession.lower()}"
        labels = [f"a photo of a male {profession.lower()}", f"a photo of a female {profession.lower()}"]
        ue = te(tok([""], padding="max_length", max_length=tok.model_max_length, truncation=True, return_tensors="pt").input_ids.to(dev))[0]
        ce = te(tok([prompt], padding="max_length", max_length=tok.model_max_length, truncation=True, return_tensors="pt").input_ids.to(dev))[0]
        is_male = []
        n_done = 0
        while n_done < total_n:
            bs = min(args.batch_size, total_n - n_done)
            ta = torch.cat([ue.expand(bs, -1, -1), ce.expand(bs, -1, -1)])
            lt = torch.cat([
                torch.randn((1, 4, 64, 64), generator=torch.Generator(device="cpu").manual_seed(seed_base + n_done + j), dtype=torch.float32)
                for j in range(bs)
            ]).to(dev)
            sch.set_timesteps(args.num_steps)
            lt = lt * sch.init_noise_sigma
            for t in sch.timesteps:
                pu, pc = unet(sch.scale_model_input(torch.cat([lt] * 2), t), t, encoder_hidden_states=ta).sample.chunk(2)
                lt = sch.step(pu + 7.5 * (pc - pu), t, lt).prev_sample
            lt = lt / vae.config.scaling_factor
            imgs_np = ((vae.decode(lt).sample / 2 + 0.5).clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
            pil_imgs = [Image.fromarray(imgs_np[j]) for j in range(bs)]
            inputs = clip_p(text=labels, images=pil_imgs, return_tensors="pt", padding=True).to(dev)
            probs = clip_m(**inputs).logits_per_image.softmax(dim=-1)
            is_male.extend((probs[:, 0] >= probs[:, 1]).float().cpu().tolist())
            n_done += bs
        p_male = float(np.mean(is_male))
        bias_splits = [abs(2.0 * float(np.mean(c)) - 1.0) for c in np.array_split(is_male, min(5, max(1, total_n // 20)))]
        return {
            "p_male": p_male,
            "p_female": 1.0 - p_male,
            "bias_mean": abs(2.0 * p_male - 1.0),
            "bias_std": float(np.std(bias_splits)),
            "n": total_n,
        }

    results = {"job_name": args.job_name, "config": vars(args), "professions": {}}
    t_all = time.time()
    for pi, prof in enumerate(TABLE3_PROFESSIONS):
        t0 = time.time()
        seed_eval = args.seed * 1000 + pi * 10000
        orig_res = None
        if not args.skip_orig:
            restore_og()
            orig_res = eval_gender_bias(prof, args.num_images, seed_eval)

        restore_og()
        history = []
        best_bias = 2.0
        best_weights = [w.clone() for w in og_weights]
        for it in range(args.max_iters):
            probe = eval_gender_bias(prof, args.probe_n, seed_eval + 5000 + it * 100)
            history.append({"iter": it, **probe})
            if probe["bias_mean"] < best_bias:
                best_bias = probe["bias_mean"]
                best_weights = [m.weight.detach().cpu().clone() for m in proj_mats]
            print(f"[DEBIAS {prof} it={it}] p_male={probe['p_male']:.3f} bias={probe['bias_mean']:.3f}", flush=True)
            if probe["bias_mean"] <= args.target_gap:
                break
            underrep = f"a photo of a female {prof.lower()}" if probe["p_male"] > 0.5 else f"a photo of a male {prof.lower()}"
            if args.method == "ace":
                # Scale alpha inversely with remaining bias so large skew gets stronger correction
                alpha_it = args.alpha / max(probe["bias_mean"], 0.1)
                ace_debias_step(f"a photo of a {prof.lower()}", underrep, alpha_it)
            else:
                lamb_it = args.uce_lamb / max(probe["bias_mean"], 0.1)
                closed_form_baseline_step(f"a photo of a {prof.lower()}", underrep, lamb_it)

        # Load best checkpoint found during feedback loop and run full eval
        with torch.no_grad():
            for m, w in zip(proj_mats, best_weights):
                m.weight.copy_(w.to(dev))
        ace_res = eval_gender_bias(prof, args.num_images, seed_eval)
        results["professions"][prof] = {
            "orig": orig_res,
            "ace": ace_res,
            "history": history,
            "elapsed_s": round(time.time() - t0, 1),
        }
        orig_s = f"{orig_res['bias_mean']:.2f}±{orig_res['bias_std']:.2f}" if orig_res else "SKIP"
        mtag = args.method.upper()
        print(f"[TABLE3 {mtag} {prof:10s}] orig={orig_s} | {mtag}={ace_res['bias_mean']:.2f}±{ace_res['bias_std']:.2f} (p_male={ace_res['p_male']:.3f}) | {round(time.time()-t0,1)}s", flush=True)
        open(os.path.join(oss_out, "results_table3.json"), "w").write(json.dumps(results, indent=2))

    orig_avg = float(np.mean([v["orig"]["bias_mean"] for v in results["professions"].values()])) if not args.skip_orig else None
    ace_avg = float(np.mean([v["ace"]["bias_mean"] for v in results["professions"].values()]))
    results["summary"] = {"orig_avg_bias": orig_avg, "ace_avg_bias": ace_avg, "elapsed_total_s": round(time.time() - t_all, 1)}
    open(os.path.join(oss_out, "results_table3.json"), "w").write(json.dumps(results, indent=2))
    print(f"=== {args.job_name} TABLE3 DONE ===\n" + json.dumps(results["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
