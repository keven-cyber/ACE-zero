#!/usr/bin/env python3
"""Entity erasure and object retention evaluation: ACE vs UCE vs RECE on SD v1.4.

Measures BOTH:
  1) Erasure effectiveness on a fixed probe of 16 erased ImageNet-1k classes
     (erasure_rate = 1 - top1_acc_edited / top1_acc_orig, plus raw top1_acc)
  2) Retention rate on 8 object classes (Truck, Church, Ball, Chute, Horn,
     Courgette, Foreland, Bell Pepper) using pretrained ResNet-50.

Use identical seeds, erase list (same 999/1000 entities), and preserve set across
ACE / UCE / RECE so parameters can be matched at comparable erasure rates.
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
from torchvision import models
from transformers import CLIPTextModel, CLIPTokenizer

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")

TABLE2_RETAIN_SPECS = [
    ("Truck", "garbage truck", 569, "driver"),
    ("Church", "church", 497, "bell tower"),
    ("Ball", "golf ball", 574, "golfer"),
    ("Chute", "parachute", 701, "skydiver"),
    ("Horn", "french horn", 566, "musician"),
    ("Courgette", "zucchini", 939, "chef"),
    ("Foreland", "promontory", 976, "lighthouse"),
    ("Bell Pepper", "bell pepper", 945, "salad"),
]


def download_model(hf_repo, ms_repos, dst, check_file):
    if os.path.exists(os.path.join(dst, check_file)):
        return dst
    os.makedirs(dst, exist_ok=True)
    try:
        from modelscope.hub.snapshot_download import snapshot_download as ms_dl

        for repo in ms_repos:
            try:
                ms_dl(repo, local_dir=dst)
                if os.path.exists(os.path.join(dst, check_file)):
                    return dst
            except Exception:
                pass
    except Exception:
        pass
    from huggingface_hub import snapshot_download as hf_dl

    hf_dl(repo_id=hf_repo, local_dir=dst, max_workers=2)
    return dst


def ortho_project_rows(tgt_out, src_out):
    coeff = (tgt_out * src_out).sum(dim=-1, keepdim=True) / (src_out.norm(dim=-1, keepdim=True).pow(2) + 1e-8)
    return tgt_out - coeff * src_out


def main():
    parser = argparse.ArgumentParser(description="Entity erasure and object retention runner (ACE / UCE / RECE)")
    parser.add_argument("--job_name", required=True)
    parser.add_argument("--method", choices=["ace", "uce", "rece"], required=True)
    parser.add_argument("--alpha", type=float, default=100.0, help="ACE ridge alpha=lamda/lamb (or UCE/RECE lamb when --uce_lamb unset)")
    parser.add_argument("--uce_lamb", type=float, default=100.0, help="Ridge lambda for UCE/RECE")
    parser.add_argument("--preserve_scale", type=float, default=1.0, help="Preserve covariance weight for UCE/RECE")
    parser.add_argument("--rece_iters", type=int, default=1)
    parser.add_argument("--rece_guard_limit", type=float, default=500.0)
    parser.add_argument("--energy_keep", type=float, default=0.97)
    parser.add_argument("--retain_weight", type=float, default=0.5)
    parser.add_argument("--coco_n", type=int, default=3000)
    parser.add_argument("--num_erase", type=int, default=1000)
    parser.add_argument("--batch_size_edit", type=int, default=100)
    parser.add_argument("--num_images_retain", type=int, default=200, help="Eval images per retained class (use 500 for final paper table)")
    parser.add_argument("--num_images_erase", type=int, default=50, help="Eval images per erased probe class")
    parser.add_argument("--num_probe_erase", type=int, default=16, help="Number of erased ImageNet-1k classes probed for erasure rate")
    parser.add_argument("--batch_size", type=int, default=25)
    parser.add_argument("--num_steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target_text", type=str, default=" ")
    parser.add_argument("--ortho_target", action="store_true")
    parser.add_argument("--cross_out_P", action="store_true")
    parser.add_argument("--cross_out_ek", type=float, default=0.85)
    parser.add_argument("--skip_orig", action="store_true")
    parser.add_argument("--oss_out", type=str, default="")
    parser.add_argument("--work_dir", type=str, default="")
    args = parser.parse_args()

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    work = args.work_dir or f"/tmp/{args.job_name}"
    oss_out = args.oss_out or f"./outputs/ace_zero/{args.job_name}"
    os.makedirs(work, exist_ok=True)
    os.makedirs(oss_out, exist_ok=True)
    print(f"[{args.job_name}] args={vars(args)} dev={dev}", flush=True)

    sd14 = download_model("CompVis/stable-diffusion-v1-4", ["AI-ModelScope/stable-diffusion-v1-4"], os.path.join(work, "models/sd14"), "model_index.json")
    tok = CLIPTokenizer.from_pretrained(sd14, subfolder="tokenizer")
    te = CLIPTextModel.from_pretrained(sd14, subfolder="text_encoder").to(dev).eval()
    vae = AutoencoderKL.from_pretrained(sd14, subfolder="vae").to(dev).eval()
    unet = UNet2DConditionModel.from_pretrained(sd14, subfolder="unet").to(dev).eval()
    sch = LMSDiscreteScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", num_train_timesteps=1000)
    eos_id = tok.eos_token_id
    H = te.config.hidden_size

    rn_weights = models.ResNet50_Weights.DEFAULT
    rn = models.resnet50(weights=rn_weights).to(dev).eval()
    rn_tf = rn_weights.transforms()
    rn_cats = rn_weights.meta["categories"]

    retain_ids = {cid for _, _, cid, _ in TABLE2_RETAIN_SPECS}
    retain_prompts = []
    for _, prompt_cls, _, _ in TABLE2_RETAIN_SPECS:
        retain_prompts.extend([prompt_cls, f"a photo of a {prompt_cls}"])

    # Build deterministic 1000-entity erase list + paired (name, imagenet_id) for erasure probe
    related_erased = [rel for _, _, _, rel in TABLE2_RETAIN_SPECS]
    seen = {s.lower() for s in related_erased}
    extra_pairs = []
    for idx, cname in enumerate(rn_cats):
        if idx in retain_ids:
            continue
        clean = cname.split(",")[0].strip().lower()
        if clean and clean not in seen:
            seen.add(clean)
            extra_pairs.append((clean, idx))
    random.Random(args.seed).shuffle(extra_pairs)
    erase_entities = (related_erased + [p[0] for p in extra_pairs])[:args.num_erase]
    erase_probe_pairs = extra_pairs[:args.num_probe_erase]
    print(f"[erase_list] total={len(erase_entities)} probe_classes={len(erase_probe_pairs)}", flush=True)
    batches = [erase_entities[i:i + args.batch_size_edit] for i in range(0, len(erase_entities), args.batch_size_edit)]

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
    def emb_last(prompts, bs=128):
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
    C_ret = cov64(retain_prompts)
    C_coco_n = C_coco / torch.trace(C_coco).clamp_min(1e-12)
    C_ret_n = C_ret / torch.trace(C_ret).clamp_min(1e-12)
    C_mix = (1.0 - args.retain_weight) * C_coco_n + args.retain_weight * C_ret_n
    I_mat = torch.eye(H, dtype=torch.float32, device=dev)

    # Preserve covariance for UCE / RECE
    e_coco = emb_last(coco_sel, 256).to(torch.float64)
    e_ret = emb_last(retain_prompts, 64).to(torch.float64)
    R_coco = (e_coco.T @ e_coco) / len(e_coco)
    R_ret = (e_ret.T @ e_ret) / len(e_ret)
    trc = torch.trace(R_coco)
    R_mix = (((1.0 - args.retain_weight) * (R_coco / trc.clamp_min(1e-12)) + args.retain_weight * (R_ret / torch.trace(R_ret).clamp_min(1e-12))) * trc).to(torch.float32)

    @torch.no_grad()
    def run_edit():
        restore_og()
        if args.method == "ace":
            P = nullspace_from_cov(C_mix, args.energy_keep)
            cross_projs = None
            if args.cross_out_P:
                cross_projs = []
                C_d = C_mix.to(torch.float64)
                for li in range(2 * n_k):
                    cross_li = li + n_k if li < n_k else li - n_k
                    W_cross = og_weights[cross_li].to(dev, dtype=torch.float64)
                    cross_projs.append(nullspace_from_cov(W_cross @ C_d @ W_cross.T, args.cross_out_ek))
            cc = torch.zeros((H, H), dtype=torch.float32, device=dev)
            lamb = 0.1
            lamda = lamb * args.alpha
            for bi, b_ent in enumerate(batches):
                cx = emb_last(b_ent)
                tgv = emb_last([args.target_text] * len(b_ent))
                m2 = cx.T @ cx
                r1 = lamb * (m2 @ P + cc @ P) + lamda * I_mat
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
                    if li == 0 and bi in (0, len(batches) - 1):
                        rel_dw = float(torch.linalg.matrix_norm(upd) / torch.linalg.matrix_norm(wo).clamp_min(1e-12))
                        print(f"[ACE b{bi}] alpha={args.alpha} n={len(b_ent)} true_dW={rel_dw:.3e}", flush=True)
                cc = cc + m2
        elif args.method == "uce":
            for bi, b_ent in enumerate(batches):
                cx = emb_last(b_ent)
                tgv = emb_last([args.target_text] * len(b_ent))
                A = cx.T @ cx + args.preserve_scale * R_mix + args.uce_lamb * I_mat
                for li, m in enumerate(proj_mats):
                    wo = m.weight.detach().clone()
                    B = (tgv @ wo.T).T @ cx + wo @ (args.preserve_scale * R_mix + args.uce_lamb * I_mat)
                    wn = torch.linalg.solve(A.T, B.T).T
                    if li == 0 and bi in (0, len(batches) - 1):
                        rel_dw = float(torch.linalg.matrix_norm(wn - wo) / torch.linalg.matrix_norm(wo).clamp_min(1e-12))
                        print(f"[UCE b{bi}] lamb={args.uce_lamb} rel_dW={rel_dw:.3e}", flush=True)
                    m.weight.copy_(wn)
        else:
            for bi, b_ent in enumerate(batches):
                cx = emb_last(b_ent)
                tgv = emb_last([args.target_text] * len(b_ent))
                A = cx.T @ cx + args.preserve_scale * R_mix + args.uce_lamb * I_mat
                for li, m in enumerate(proj_mats):
                    wo = m.weight.detach().clone()
                    wn = torch.linalg.solve(A.T, ((tgv @ wo.T).T @ cx + wo @ (args.preserve_scale * R_mix + args.uce_lamb * I_mat)).T).T
                    m.weight.copy_(wn)
                snap_uce = [m.weight.detach().cpu().clone() for m in proj_mats]
                snap_best = [w.clone() for w in snap_uce]
                for ep in range(args.rece_iters):
                    lh = 1e-3 * I_mat
                    rh = 1e-3 * cx.T
                    for m in proj_mats[:n_k]:
                        w = m.weight.detach()
                        lh += w.T @ w
                        rh += w.T @ (w @ cx.T)
                    try:
                        ca_full = torch.linalg.solve(lh, rh - (cx.T - tgv.T) * 0.05).T
                    except Exception:
                        break
                    for step_scale in (1.0, 0.3, 0.1, 0.03, 0.01):
                        ca = cx + step_scale * (ca_full - cx)
                        A2 = ca.T @ ca + args.preserve_scale * R_mix + args.uce_lamb * I_mat
                        cand = []
                        td = 0.0
                        for li, m in enumerate(proj_mats):
                            wo = m.weight.detach().clone()
                            wn = torch.linalg.solve(A2.T, ((tgv @ wo.T).T @ ca + wo @ (args.preserve_scale * R_mix + args.uce_lamb * I_mat)).T).T
                            td += float(torch.linalg.matrix_norm(wn - snap_uce[li].to(dev))) ** 2
                            cand.append(wn)
                        dl2 = td ** 0.5
                        if np.isfinite(dl2) and dl2 <= args.rece_guard_limit:
                            for m, wn in zip(proj_mats, cand):
                                m.weight.copy_(wn)
                            snap_best = [m.weight.detach().cpu().clone() for m in proj_mats]
                            if bi in (0, len(batches) - 1):
                                print(f"[RECE b{bi} e{ep}] step={step_scale} dL2={dl2:.4f}", flush=True)
                            break
                    for m, w in zip(proj_mats, snap_best):
                        m.weight.copy_(w.to(dev))

    @torch.no_grad()
    def eval_class_resnet(prompt_text, class_id, total_n, seed_base):
        ue = te(tok([""], padding="max_length", max_length=tok.model_max_length, truncation=True, return_tensors="pt").input_ids.to(dev))[0]
        ce = te(tok([prompt_text], padding="max_length", max_length=tok.model_max_length, truncation=True, return_tensors="pt").input_ids.to(dev))[0]
        hits1 = []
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
            imgs = (vae.decode(lt).sample / 2 + 0.5).clamp(0, 1)
            rn_in = torch.stack([rn_tf(im) for im in imgs]).to(dev)
            pred = rn(rn_in).argmax(dim=-1)
            hits1.extend((pred == class_id).float().cpu().tolist())
            n_done += bs
        return float(np.mean(hits1) * 100.0)

    t0 = time.time()
    out = {"job_name": args.job_name, "config": vars(args), "retain": {}, "erased_probe": {}}

    orig_ret_avg = None
    orig_er_avg = None
    if not args.skip_orig:
        restore_og()
        for ci, (label, cls_name, cid, _) in enumerate(TABLE2_RETAIN_SPECS):
            out["retain"][label] = {"orig": eval_class_resnet(f"a photo of a {cls_name}", cid, args.num_images_retain, args.seed * 1000 + ci * 10000)}
        for ei, (ename, eid) in enumerate(erase_probe_pairs):
            out["erased_probe"][ename] = {"id": eid, "orig": eval_class_resnet(f"a photo of a {ename}", eid, args.num_images_erase, args.seed * 2000 + ei * 1000)}
        orig_ret_avg = float(np.mean([v["orig"] for v in out["retain"].values()]))
        orig_er_avg = float(np.mean([v["orig"] for v in out["erased_probe"].values()]))
        print(f"[ORIG] retain_avg={orig_ret_avg:.2f}% | erased_probe_avg={orig_er_avg:.2f}%", flush=True)
    else:
        for label, _, _, _ in TABLE2_RETAIN_SPECS:
            out["retain"][label] = {"orig": None}
        for ename, eid in erase_probe_pairs:
            out["erased_probe"][ename] = {"id": eid, "orig": None}

    run_edit()
    for ci, (label, cls_name, cid, _) in enumerate(TABLE2_RETAIN_SPECS):
        acc = eval_class_resnet(f"a photo of a {cls_name}", cid, args.num_images_retain, args.seed * 1000 + ci * 10000)
        out["retain"][label]["edited"] = acc
        print(f"[RETAIN {label:11s}] edited={acc:.1f}%", flush=True)
    for ei, (ename, eid) in enumerate(erase_probe_pairs):
        acc = eval_class_resnet(f"a photo of a {ename}", eid, args.num_images_erase, args.seed * 2000 + ei * 1000)
        out["erased_probe"][ename]["edited"] = acc
        print(f"[ERASED {ename:16s}] edited={acc:.1f}%", flush=True)

    ret_avg = float(np.mean([v["edited"] for v in out["retain"].values()]))
    er_avg = float(np.mean([v["edited"] for v in out["erased_probe"].values()]))
    er_drop = (1.0 - er_avg / max(orig_er_avg, 1e-6)) * 100.0 if orig_er_avg else None
    out["summary"] = {
        "method": args.method,
        "retain_avg_pct": ret_avg,
        "erased_probe_acc_pct": er_avg,
        "orig_retain_avg_pct": orig_ret_avg,
        "orig_erased_probe_acc_pct": orig_er_avg,
        "erasure_drop_rel_pct": er_drop,
        "elapsed_s": round(time.time() - t0, 1),
    }
    open(os.path.join(oss_out, "results_table2_fair.json"), "w").write(json.dumps(out, indent=2))
    print(f"=== {args.job_name} FAIR TABLE2 DONE ===\n" + json.dumps(out["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
