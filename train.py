"""Train the encoder + quantizer in front of a frozen pretrained decoder.

    python train.py --modality image --variant B
    python train.py --modality audio --variant A --steps 3000
    python train.py --modality audio --variant B --steps 20 --smoke    # random data + random decoder, no downloads

Loss = reconstruction through the frozen decoder
           image: L1 + lpips_weight * LPIPS       audio: multi-resolution STFT + 0.1 * L1
     + latent_weight * relative MSE(latent, teacher latent)      match the pretrained encoder's latent
     + quantizer loss (codebook / commitment, 0 for FSQ)
Only the encoder, quantizer and the bridge are trained. Logs go to runs/<modality>_<variant>/log.jsonl.
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from tok.metrics import CodeStats
from tok.modalities import MODALITIES, bits_per_item, build_tokenizer, latent_loss
from tok.quantizers import VARIANTS


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", default="image", choices=list(MODALITIES))
    ap.add_argument("--variant", default="B", choices=list(VARIANTS))
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch-size", type=int, default=None, help="default: 64 images or 32 audio clips")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--latent-weight", type=float, default=1.0)
    ap.add_argument("--lpips-weight", type=float, default=1.0, help="images only")
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--train-split", default="train-clean-100", help="audio only: folder name of the train split")
    ap.add_argument("--out", default=None, help="default: runs/<modality>_<variant>")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pt")
    ap.add_argument("--smoke", action="store_true", help="random data + random-weight decoder (pipeline check)")
    return ap.parse_args()


def main():
    args = parse()
    spec = MODALITIES[args.modality]
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out or f"runs/{args.modality}_{args.variant}")
    out.mkdir(parents=True, exist_ok=True)

    print(f"loading {args.modality} data from {args.data_root} ...", flush=True)
    loader = DataLoader(spec.train_set(args), batch_size=args.batch_size or spec.batch_size, shuffle=True,
                        drop_last=True, num_workers=0 if args.smoke else args.num_workers,
                        generator=torch.Generator().manual_seed(args.seed))
    print(f"{len(loader.dataset):,} training items; loading the pretrained decoder ...", flush=True)
    model = build_tokenizer(args.modality, args.variant, args.smoke).to(device)
    lpips_fn = None
    if args.modality == "image" and args.lpips_weight > 0:
        import lpips
        lpips_fn = lpips.LPIPS(net="vgg", verbose=False).to(device).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=args.lr, weight_decay=0.0)
    stats = CodeStats(model.quantizer.num_codes, spec.stages)

    step = 0
    if args.resume and (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location=device)
        model.load_state_dict(ck["model"], strict=False)
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print(f"resumed from step {step}")

    def save():
        # the frozen decoder is not saved; it is reloaded from the hub
        state = {k: v for k, v in model.state_dict().items() if not k.startswith("decoder.")}
        torch.save({"model": state, "opt": opt.state_dict(), "modality": args.modality, "variant": args.variant,
                    "step": step, "smoke": args.smoke}, out / "last.pt")

    print(f"{args.modality} {args.variant} ({VARIANTS[args.variant]}): {bits_per_item(args.modality, model):.0f} "
          f"bits/{spec.unit}, {sum(p.numel() for p in model.trainable_parameters()) / 1e6:.2f}M trainable params, "
          f"device {device}", flush=True)
    # bf16 only where the GPU supports it (not on T4/P100, where it is slow); quantizers always run in fp32
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False)
    amp = dict(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16)
    log = open(out / "log.jsonl", "a")
    sums, t0 = {}, time.time()
    model.train()
    while step < args.steps:
        for x in loader:
            x = x.to(device, non_blocking=True)
            with torch.autocast(**amp):
                x_hat, latent, idx, q_loss = model(x)
                target = model.decoder.teacher_latents(x)
            recon, terms = spec.recon_loss(x_hat.float(), x, args, lpips_fn)
            terms.update(latent=latent_loss(latent, target), quantizer=q_loss)
            loss = recon + args.latent_weight * terms["latent"] + terms["quantizer"]

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
            opt.step()
            step += 1

            stats.update(idx, step)
            for k, v in {"loss": loss, **terms}.items():
                sums[k] = sums.get(k, 0.0) + float(v.detach())
            if step == 1:
                print(f"first step done in {time.time() - t0:.1f} s; a progress line follows every "
                      f"{args.log_every} steps", flush=True)
            if step % args.log_every == 0 or step == args.steps:
                n = args.log_every if step % args.log_every == 0 else step % args.log_every
                row = {"step": step, **{k: v / n for k, v in sums.items()}, "usage": stats.usage(),
                       "perplexity": stats.perplexity(), "dead_codes": stats.dead(step),
                       "usage_per_stage": stats.usage_per_stage(), "sec_per_step": (time.time() - t0) / n}
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(f"step {step:6d} | loss {row['loss']:.4f} | usage {row['usage']:.3f} | "
                      f"ppl {row['perplexity']:7.1f} | dead {row['dead_codes']:5d} | "
                      f"{row['sec_per_step']:.2f} s/step", flush=True)
                stats.reset_counts()
                sums, t0 = {}, time.time()
            if step % args.save_every == 0 or step == args.steps:
                save()
            if step >= args.steps:
                break
    print(f"saved {out / 'last.pt'}")


if __name__ == "__main__":
    main()
