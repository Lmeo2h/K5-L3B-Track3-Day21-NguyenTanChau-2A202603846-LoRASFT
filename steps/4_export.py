#!/usr/bin/env python3
"""Step 4 · Merge → GGUF → quantise → serve → re-run the dev slice (20′).

    python steps/4_export.py --adapter adapters/n21-lora                 # f16 + Q8_0 + Q4_K_M
    python steps/4_export.py --adapter adapters/n21-lora --limit 30 --quants Q4_K_M

Needs llama.cpp: macOS `brew install llama.cpp`; Linux/Colab: the script downloads the pinned prebuilt
build (and auto-builds `llama-server` for sm_75 if prebuilt CUDA 12.8 cannot see CUDA0 on Colab T4).
Supports automatic skip of existing GGUF files, per-file resume, and immediate Drive backup via --backup-dir.
Compares every exported file against the pre-export score in results/adapted-<contract>-zero.json.
Free track: --bench <same benchmark as step 3> [--model <base>] compares against results/adapted-custom-zero.json.
"""
import argparse
import json
import os
import platform
import shutil
from pathlib import Path

from _common import ROOT, banner

from labkit import data, evaluate, export
from labkit.generate import ServerBackend

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", required=True)
ap.add_argument("--contract", default="tool", choices=["tool", "sql"])
ap.add_argument("--quants", nargs="+", default=["Q8_0", "Q4_K_M"])
ap.add_argument("--k", type=int, default=3)
ap.add_argument("--limit", type=int)
ap.add_argument("--port", type=int, default=8090, help="llama-server port (Colab already uses 8080)")
ap.add_argument("--ctx", type=int, default=16384, help="llama-server total context size across -np slots")
ap.add_argument("--parallel", type=int, default=8, help="llama-server -np slots & ServerBackend max_workers")
ap.add_argument("--no-flash-attn", action="store_true", help="disable -fa on")
ap.add_argument("--force", action="store_true", help="force re-merge/convert/quantize and re-evaluate all files")
ap.add_argument("--backup-dir", help="optional backup folder (e.g. Google Drive) synced after GGUF & each file")
ap.add_argument("--server-cache-dir", help="optional cache folder for compiled sm_75 llama-server binary")
ap.add_argument("--no-template-kwargs", action="store_true",
                help="experiment: do NOT send enable_thinking=false to the server (what changes?)")
ap.add_argument("--bench", help="free track: re-run YOUR benchmark on the GGUF (same file as step 3)")
ap.add_argument("--model", default="Qwen/Qwen3-0.6B", help="free track: the base model of the adapter")
ap.add_argument("--scorer", default="exact")
ap.add_argument("--threshold", type=float)
ap.add_argument("--max-new", type=int, default=256)
a = ap.parse_args()

backup_root = Path(a.backup_dir) if a.backup_dir else None
cache_dir = Path(a.server_cache_dir) if a.server_cache_dir else (backup_root / "llama-bin-sm75" if backup_root else None)


def _backup_file(src: Path, subdir: str) -> None:
    if not backup_root or not src.exists():
        return
    dst = backup_root / subdir / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size == src.stat().st_size and int(dst.stat().st_mtime) >= int(src.stat().st_mtime):
        return
    shutil.copy2(src, dst)
    print(f"  [Backup] → {dst}", flush=True)


(ROOT / "out").mkdir(exist_ok=True)
f16 = ROOT / "out" / ("custom-f16.gguf" if a.bench else "n21-f16.gguf")
quant_files = [f16.with_name(f16.name.replace("-f16", f"-{q}")) for q in a.quants]
need_convert = a.force or not f16.exists()
need_quant = a.force or any(not qf.exists() for qf in quant_files)

tools = export.llama_tools()
has_cached_srv = bool(cache_dir and (cache_dir / "llama-server").exists())
if (need_quant and not tools["quantize"]) or (not tools["server"] and not has_cached_srv):
    tools.update(export.fetch_binaries())

gpu = int(os.environ.get("N21_GPU_LAYERS", 99 if platform.system() == "Darwin" else 0))
if gpu > 0:
    tools["server"] = export.ensure_gpu_server(tools, cache_dir=cache_dir)

src = Path(tools["src"]) if tools["convert"] else (export.fetch_converter() if need_convert else None)

if need_convert:
    banner("merge")
    merged = export.merge(a.adapter, "out/merged", model_id=a.model)
    banner("convert → GGUF f16")
    f16 = export.convert(merged, f16, src)
else:
    print(f"↻ Bỏ qua merge/convert: đã có {f16}")

files = [f16]
for q, qf in zip(a.quants, quant_files):
    if a.force or not qf.exists():
        qf = export.quantize(tools["quantize"], f16, q)
    else:
        print(f"↻ Bỏ qua quantize {q}: đã có {qf}")
    files.append(qf)

for f in files:
    _backup_file(f, "gguf")

tpl = export.gguf_template(files[-1], src)
print(f"chat template stored in GGUF: {'yes' if tpl else 'NO'} ({len(tpl or '')} chars)")

if a.no_template_kwargs:
    import labkit.prompts as P
    P.chat_kwargs = lambda: {}

if a.bench:      # free track
    from labkit import custom
    bench = custom.Bench(a.bench, default_scorer=a.scorer, threshold=a.threshold)
    dev = bench.items[: a.limit or None]
    before = json.loads((ROOT / "results" / "adapted-custom-zero.json").read_text(encoding="utf-8"))
    want_ids = sorted(it["id"] for it in dev)
else:
    dev = [t for t in data.load_tasks() if t["split"] == "dev" and t["contract"] == a.contract][: a.limit or None]
    before = json.loads((ROOT / "results" / f"adapted-{a.contract}-zero.json").read_text(encoding="utf-8"))
    want_ids = sorted(t["task_id"] for t in dev)

rows = [before | {"name": "adapted (HF, trước export)"}]
for f in files:
    saved = ROOT / "results" / f"export-{f.stem}.json"
    reused = False
    if not a.force and not a.no_template_kwargs and saved.exists():
        try:
            cached = json.loads(saved.read_text(encoding="utf-8"))
            if cached.get("task_ids") == want_ids and cached.get("k") == a.k and cached.get("label") == "live":
                cached["name"] = f.name
                cached["size_mb"] = cached.get("size_mb") or round(f.stat().st_size / 1e6, 1)
                print(f"↻ Resume {f.name}: dùng kết quả đã chấm tại {saved.relative_to(ROOT)} "
                      f"(pass^k={cached['pass_k']:.2f}, wall_s={cached.get('wall_s')})")
                rows.append(cached)
                _backup_file(saved, "results")
                reused = True
        except Exception:
            pass
    if reused:
        continue

    banner(f"serve {f.name} (-ngl {gpu} -c {a.ctx} -np {a.parallel} -fa {'off' if a.no_flash_attn else 'on'})")
    with export.Server(tools["server"], f, port=a.port, ctx=a.ctx, gpu_layers=gpu,
                       parallel=a.parallel, flash_attn=not a.no_flash_attn) as srv:
        be = ServerBackend(srv.url, label=f.name, max_workers=a.parallel)
        r = (custom.evaluate(be, bench, dev, mode="zero", k=a.k, max_new_tokens=a.max_new, label="live") if a.bench
             else evaluate.run(be, dev, a.contract, mode="zero", k=a.k, label="live"))
    r["name"] = f.name
    r["size_mb"] = round(f.stat().st_size / 1e6, 1)
    saved_out = evaluate.save(r, "export-" + f.stem)
    _backup_file(saved_out, "results")
    rows.append(r)

# the pre-export reference must cover exactly the tasks the exported files were run on
ids = rows[1]["task_ids"] if len(rows) > 1 else []
if ids != before["task_ids"]:
    per = {t: before["per_task"][t] for t in ids}
    rows[0] = before | {"name": "adapted (HF, trước export · cùng task)", "task_ids": ids, "n_tasks": len(ids),
                        "pass_k": round(sum(v == before["k"] for v in per.values()) / len(per), 4),
                        "pass1": round(sum(per.values()) / (len(per) * before["k"]), 4)}
ids_ok = all(r["task_ids"] == rows[0]["task_ids"] for r in rows[1:])
out = {"files": [{"file": r["name"], "size_mb": r.get("size_mb"), "pass_k": r["pass_k"], "pass1": r["pass1"],
                  "format": r["format"]} for r in rows],
       "template_in_gguf": bool(tpl), "same_task_ids": bool(ids_ok), "template_kwargs_sent": not a.no_template_kwargs,
       "track": "free" if a.bench else "logix", "bench": a.bench}
export_json = ROOT / "results" / "export.json"
export_json.write_text(json.dumps(out, indent=1), encoding="utf-8")
_backup_file(export_json, "results")
print("\n" + evaluate.table(rows))
print(json.dumps(out, indent=1))
