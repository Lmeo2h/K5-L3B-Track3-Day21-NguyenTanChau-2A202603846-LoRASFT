#!/usr/bin/env python3
"""Step 5 (Bonus) · Three isolated bonus experiments (+10 pts total), saved strictly under results/bonus/.

Never modifies or overwrites the main deliverables in results/ (compare.json, export.json, etc.).
Supports skip of existing GGUF files, per-file resume, CUDA0 auto-verification/build for Colab T4 (sm_75),
optimized llama-server flags (-fa on, -c 16384, -np 8), and immediate backup to Google Drive via --backup-dir.

Experiments:
  --exp no-template-kwargs   (+2 pts) Re-evaluate exported GGUF files WITHOUT enable_thinking=false
  --exp qv-target            (+3 pts) Train & eval --target q_proj,v_proj at equivalent params (r=70, α=140)
                                      vs all-linear (r=16, α=32) — testing "LoRA Without Regret"
  --exp dual-contract        (+5 pts) Train both LogiX contracts (--contracts tool sql) + evaluate both AND
                                      run an untrained OOD regression check (Vietnamese order JSON extraction)
  --exp all                           Run all three bonus experiments in order

Examples:
    N21_GPU_LAYERS=99 python steps/5_bonus.py --exp no-template-kwargs
    python steps/5_bonus.py --exp qv-target --batch 8
    python steps/5_bonus.py --exp dual-contract --batch 8
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import random
import shutil
from pathlib import Path

from _common import ROOT, banner

from labkit import custom, data, evaluate, export, prompts
from labkit.generate import HFBackend, ServerBackend
from labkit.train import Config, train

BONUS_DIR = ROOT / "results" / "bonus"


def _free_gpu() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _load_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _backup_file(src: Path, backup_root: Path | None, subdir: str) -> None:
    if not backup_root or not src.exists():
        return
    dst = backup_root / subdir / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size == src.stat().st_size and int(dst.stat().st_mtime) >= int(src.stat().st_mtime):
        return
    shutil.copy2(src, dst)
    print(f"  [Backup] → {dst}", flush=True)


def _save_bonus(obj: dict, name: str, backup_root: Path | None = None) -> Path:
    BONUS_DIR.mkdir(parents=True, exist_ok=True)
    out = BONUS_DIR / f"{name}.json"
    out.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    _backup_file(out, backup_root, "results/bonus")
    return out


def _save_bonus_md(text: str, name: str, backup_root: Path | None = None) -> Path:
    BONUS_DIR.mkdir(parents=True, exist_ok=True)
    out = BONUS_DIR / f"{name}.md"
    out.write_text(text, encoding="utf-8")
    _backup_file(out, backup_root, "results/bonus")
    return out


def _fmt(v, spec: str = ".2f") -> str:
    return "—" if v is None else format(v, spec)


def _pick_dev(contract: str, limit: int | None = None, task_ids: list[str] | None = None) -> list[dict]:
    dev = [t for t in data.load_tasks() if t["split"] == "dev" and t["contract"] == contract]
    if task_ids is not None:
        wanted = set(task_ids)
        return [t for t in dev if t["task_id"] in wanted]
    return dev[:limit] if limit else dev


def _avg_trial_stats(res: dict) -> dict:
    trials = res.get("trials") or []
    if not trials:
        return {"avg_completion_tokens": 0.0, "avg_prompt_tokens": 0.0, "avg_turns": 0.0}
    n = len(trials)
    return {
        "avg_completion_tokens": round(sum(t.get("completion_tokens", 0) for t in trials) / n, 1),
        "avg_prompt_tokens": round(sum(t.get("prompt_tokens", 0) for t in trials) / n, 1),
        "avg_turns": round(sum(t.get("turns", 1) for t in trials) / n, 2),
    }


# =============================================================================
# Bonus 1 (+2 pts): Export round-trip with --no-template-kwargs
# =============================================================================
def run_no_template_kwargs(a) -> dict:
    banner("BONUS 1 (+2đ) · Export round-trip với --no-template-kwargs (bỏ enable_thinking=false)")
    (ROOT / "out").mkdir(exist_ok=True)
    backup_root = Path(a.backup_dir) if a.backup_dir else None
    cache_dir = Path(a.server_cache_dir) if a.server_cache_dir else (backup_root / "llama-bin-sm75" if backup_root else None)

    # Match the exact dev task_ids evaluated by step 4 (results/export-*.json) when available
    ref_export = _load_json(ROOT / "results" / "export.json")
    ref_ids = None
    ref_by_file: dict[str, dict] = {}
    if ref_export:
        for entry in ref_export.get("files", []):
            ref_by_file[entry["file"]] = entry
        for p in sorted((ROOT / "results").glob("export-*.json")):
            j = _load_json(p)
            if j and j.get("task_ids"):
                ref_ids = j["task_ids"]
                break

    dev = _pick_dev("tool", limit=a.limit if ref_ids is None else None, task_ids=ref_ids if a.limit is None else None)
    want_ids = sorted(t["task_id"] for t in dev)
    print(f"Đánh giá trên {len(dev)} dev task (contract=tool, k={a.k}, T={a.temperature})")

    f16 = ROOT / "out" / "n21-f16.gguf"
    quant_files = [f16.with_name(f16.name.replace("-f16", f"-{q}")) for q in a.quants]
    need_convert = not f16.exists()
    need_quant = any(not qf.exists() for qf in quant_files)

    tools = export.llama_tools()
    has_cached_srv = bool(cache_dir and (cache_dir / "llama-server").exists())
    if (need_quant and not tools["quantize"]) or (not tools["server"] and not has_cached_srv):
        tools.update(export.fetch_binaries())

    gpu = int(os.environ.get("N21_GPU_LAYERS", 99 if platform.system() == "Darwin" else 0))
    if gpu > 0:
        tools["server"] = export.ensure_gpu_server(tools, cache_dir=cache_dir)

    if need_convert:
        src = Path(tools["src"]) if tools["convert"] else export.fetch_converter()
        merged = export.merge(a.adapter, "out/merged")
        f16 = export.convert(merged, f16, src)
    else:
        print(f"↻ Bỏ qua merge/convert: đã có {f16}")

    files = [f16]
    for q, qf in zip(a.quants, quant_files):
        if not qf.exists():
            qf = export.quantize(tools["quantize"], f16, q)
        else:
            print(f"↻ Bỏ qua quantize {q}: đã có {qf}")
        files.append(qf)

    for f in files:
        _backup_file(f, backup_root, "gguf")

    print(f"llama-server: -ngl {gpu} -c {a.ctx} -np {a.parallel} -fa {'off' if a.no_flash_attn else 'on'} · port={a.port}")

    orig_chat_kwargs = prompts.chat_kwargs
    prompts.chat_kwargs = lambda: {}
    rows = []
    comparisons = []
    try:
        for f in files:
            saved = BONUS_DIR / f"export-notkw-{f.stem}.json"
            r = None
            if not a.force and saved.exists():
                cached = _load_json(saved)
                if (cached and cached.get("task_ids") == want_ids and cached.get("k") == a.k
                        and cached.get("template_kwargs_sent") is False):
                    r = cached
                    r["name"] = f"{f.name} (no-kw)"
                    r["size_mb"] = r.get("size_mb") or round(f.stat().st_size / 1e6, 1)
                    r["trial_stats"] = r.get("trial_stats") or _avg_trial_stats(r)
                    print(f"↻ Resume {f.name} (no-kw): dùng kết quả đã chấm tại {saved.relative_to(ROOT)} "
                          f"(pass^k={r['pass_k']:.2f}, wall_s={r.get('wall_s')})")
                    _backup_file(saved, backup_root, "results/bonus")

            if r is None:
                banner(f"serve {f.name} (--no-template-kwargs)")
                with export.Server(tools["server"], f, port=a.port, ctx=a.ctx, gpu_layers=gpu,
                                   parallel=a.parallel, flash_attn=not a.no_flash_attn) as srv:
                    be = ServerBackend(srv.url, label=f"{f.name} (no-template-kwargs)", max_workers=a.parallel)
                    r = evaluate.run(be, dev, "tool", mode="zero", k=a.k, temperature=a.temperature, label="live")
                r["name"] = f"{f.name} (no-kw)"
                r["size_mb"] = round(f.stat().st_size / 1e6, 1)
                r["template_kwargs_sent"] = False
                r["adapter"] = a.adapter
                r["adapter_origin"] = "student"
                r["evaluation"] = "live"
                r["trial_stats"] = _avg_trial_stats(r)
                _save_bonus(r, "export-notkw-" + f.stem, backup_root=backup_root)

            rows.append(r)

            base_ref = ref_by_file.get(f.name)
            comparisons.append({
                "file": f.name,
                "size_mb": r["size_mb"],
                "with_kwargs_pass_k": base_ref["pass_k"] if base_ref else None,
                "no_kwargs_pass_k": r["pass_k"],
                "delta_pass_k": round(r["pass_k"] - base_ref["pass_k"], 4) if base_ref else None,
                "with_kwargs_pass1": base_ref["pass1"] if base_ref else None,
                "no_kwargs_pass1": r["pass1"],
                "delta_pass1": round(r["pass1"] - base_ref["pass1"], 4) if base_ref else None,
                "with_kwargs_format": base_ref["format"] if base_ref else None,
                "no_kwargs_format": r["format"],
                "no_kwargs_tokens_per_solved": r["tokens_per_solved"],
                "no_kwargs_avg_completion_tokens": r["trial_stats"]["avg_completion_tokens"],
                "top_failures": r["failures"][:4],
            })
    finally:
        prompts.chat_kwargs = orig_chat_kwargs

    summary = {
        "experiment": "export_no_template_kwargs",
        "adapter": a.adapter,
        "k": a.k,
        "temperature": a.temperature,
        "n_tasks": len(dev),
        "task_ids": [t["task_id"] for t in dev],
        "same_task_ids_as_export": bool(ref_ids and sorted(ref_ids) == want_ids),
        "template_kwargs_sent": False,
        "comparisons": comparisons,
    }
    _save_bonus(summary, "bonus_no_template_kwargs", backup_root=backup_root)

    lines = [
        "# Bonus 1 (+2đ) · Export GGUF với `--no-template-kwargs`",
        "",
        f"Số dev task: **{len(dev)}** (k = {a.k}, T = {a.temperature}, `same_task_ids_as_export = {summary['same_task_ids_as_export']}`).",
        "",
        "| File | MB | pass^k (có `enable_thinking=false`) | pass^k (`--no-template-kwargs`) | Δ pass^k | pass^1 (no-kw) | format (no-kw) | avg ctok/trial | tok/solved (no-kw) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in comparisons:
        wk = f"{c['with_kwargs_pass_k']:.2f}" if c["with_kwargs_pass_k"] is not None else "—"
        dk = f"{c['delta_pass_k']:+.2f}" if c["delta_pass_k"] is not None else "—"
        lines.append(
            f"| `{c['file']}` | {c['size_mb']} | {wk} | {c['no_kwargs_pass_k']:.2f} | {dk} | "
            f"{c['no_kwargs_pass1']:.2f} | {c['no_kwargs_format']:.2f} | {c['no_kwargs_avg_completion_tokens']} | "
            f"{c['no_kwargs_tokens_per_solved'] or '—'} |"
        )
    lines += ["", "## Chi tiết chạy (`--no-template-kwargs`)", "", evaluate.table(rows), ""]
    md = "\n".join(lines)
    _save_bonus_md(md, "bonus_no_template_kwargs", backup_root=backup_root)
    print("\n" + md)
    return summary


# =============================================================================
# Bonus 2 (+3 pts): --target q_proj,v_proj (r=70, α=140) vs all-linear (r=16, α=32)
# =============================================================================
def run_qv_target(a) -> dict:
    banner(f"BONUS 2 (+3đ) · So sánh --target q_proj,v_proj (r={a.qv_r}, α={a.qv_alpha}) vs all-linear (r=16, α=32)")
    backup_root = Path(a.backup_dir) if a.backup_dir else None
    out_dir = ROOT / a.qv_out
    if a.skip_train and (out_dir / "adapter_config.json").exists():
        print(f"Bỏ qua train: dùng adapter có sẵn tại {out_dir}")
        qv_meta = _load_json(out_dir / "train_meta.json")
    else:
        cfg = Config(
            contracts=("tool",),
            r=a.qv_r,
            alpha=a.qv_alpha,
            lr=a.lr,
            epochs=a.epochs,
            target_modules=["q_proj", "v_proj"],
            out=a.qv_out,
            batch_size=a.train_batch,
        )
        qv_meta = train(cfg)
        _free_gpu()

    dev_tool = _pick_dev("tool", limit=a.limit)
    dev_sql = _pick_dev("sql", limit=a.limit)

    adapted = HFBackend(adapter=str(out_dir))
    banner("eval bonus-qv-r70 · tool · zero")
    r_tool = evaluate.run(adapted, dev_tool, "tool", mode="zero", k=a.k, temperature=a.temperature,
                          batch_size=a.batch, label="live")
    r_tool.update(name="adapted-qv-r70-tool-zero", adapter=a.qv_out, adapter_origin="student", evaluation="live")
    _save_bonus(r_tool, "adapted-qv-r70-tool-zero", backup_root=backup_root)

    banner("eval bonus-qv-r70 · sql · few (regression)")
    r_sql = evaluate.run(adapted, dev_sql, "sql", mode="few", k=a.k, temperature=a.temperature,
                         batch_size=a.batch, label="live")
    r_sql.update(name="adapted-qv-r70-sql-few", adapter=a.qv_out, adapter_origin="student", evaluation="live")
    _save_bonus(r_sql, "adapted-qv-r70-sql-few", backup_root=backup_root)

    del adapted
    _free_gpu()

    base_cmp = _load_json(ROOT / "results" / "compare.json")
    all_tool = _load_json(ROOT / "results" / "adapted-tool-zero.json")
    all_sql = _load_json(ROOT / "results" / "adapted-sql-few.json")
    all_meta = _load_json(ROOT / a.adapter / "train_meta.json")
    base_sql = _load_json(ROOT / "results" / "base-sql-few.json")

    same_tool_ids = bool(all_tool and all_tool["task_ids"] == r_tool["task_ids"])
    same_sql_ids = bool(all_sql and all_sql["task_ids"] == r_sql["task_ids"])

    summary = {
        "experiment": "target_qv_vs_all_linear",
        "k": a.k,
        "temperature": a.temperature,
        "same_tool_task_ids": same_tool_ids,
        "same_sql_task_ids": same_sql_ids,
        "base_best": {
            "prompt": base_cmp["best_base_prompt"] if base_cmp else None,
            "tool_pass_k": base_cmp["pass_k"]["base_best"] if base_cmp else None,
            "tool_tokens_per_solved": base_cmp["tokens_per_solved"]["base_best"] if base_cmp else None,
            "sql_pass_k": base_sql["pass_k"] if base_sql else None,
        },
        "all_linear": {
            "adapter": a.adapter,
            "target_modules": "all-linear",
            "r": 16, "alpha": 32, "scaling": 2.0,
            "trainable_params": all_meta["trainable_params"] if all_meta else 10_092_544,
            "wall_s": all_meta["wall_s"] if all_meta else None,
            "tool_pass1": all_tool["pass1"] if all_tool else None,
            "tool_pass_k": all_tool["pass_k"] if all_tool else None,
            "tool_format": all_tool["format"] if all_tool else None,
            "tool_tokens_per_solved": all_tool["tokens_per_solved"] if all_tool else None,
            "sql_pass_k": all_sql["pass_k"] if all_sql else None,
            "sql_delta_vs_base": round(all_sql["pass_k"] - base_sql["pass_k"], 4) if (all_sql and base_sql) else None,
        },
        "qv_only": {
            "adapter": a.qv_out,
            "target_modules": ["q_proj", "v_proj"],
            "r": a.qv_r, "alpha": a.qv_alpha, "scaling": round(a.qv_alpha / a.qv_r, 4),
            "trainable_params": qv_meta["trainable_params"] if qv_meta else None,
            "wall_s": qv_meta["wall_s"] if qv_meta else None,
            "tool_pass1": r_tool["pass1"],
            "tool_pass_k": r_tool["pass_k"],
            "tool_format": r_tool["format"],
            "tool_tokens_per_solved": r_tool["tokens_per_solved"],
            "sql_pass_k": r_sql["pass_k"],
            "sql_delta_vs_base": round(r_sql["pass_k"] - base_sql["pass_k"], 4) if base_sql else None,
            "tool_failures": r_tool["failures"][:4],
        },
        "delta_qv_minus_all_linear": {
            "tool_pass_k": round(r_tool["pass_k"] - all_tool["pass_k"], 4) if all_tool else None,
            "tool_pass1": round(r_tool["pass1"] - all_tool["pass1"], 4) if all_tool else None,
            "sql_pass_k": round(r_sql["pass_k"] - all_sql["pass_k"], 4) if all_sql else None,
        },
    }
    _save_bonus(summary, "bonus_qv_target", backup_root=backup_root)

    al, qv = summary["all_linear"], summary["qv_only"]
    al_row = (
        f"| `all-linear` (mặc định) | 7 linear (attn+MLP) | 16 / 32 (2.0) | {al['trainable_params']:,} | "
        f"{_fmt(al['tool_pass1'])} | {_fmt(al['tool_pass_k'])} | {_fmt(al['tool_format'])} | "
        f"{al['tool_tokens_per_solved'] or '—'} | {_fmt(al['sql_pass_k'])} |"
    )
    qv_row = (
        f"| `q_proj,v_proj` (chỉ attn) | `q_proj,v_proj` | {qv['r']} / {qv['alpha']} ({qv['scaling']}) | "
        f"{(qv['trainable_params'] or 0):,} | {_fmt(qv['tool_pass1'])} | {_fmt(qv['tool_pass_k'])} | "
        f"{_fmt(qv['tool_format'])} | {qv['tool_tokens_per_solved'] or '—'} | {_fmt(qv['sql_pass_k'])} |"
    )
    lines = [
        "# Bonus 2 (+3đ) · So sánh `--target q_proj,v_proj` vs `all-linear` ở số tham số tương đương",
        "",
        f"Cùng dev task IDs: tool=`{same_tool_ids}`, sql=`{same_sql_ids}` (k = {a.k}, T = {a.temperature}).",
        "",
        "| Cấu hình | Target modules | r / α (α/r) | Trainable params | tool pass^1 | tool pass^k | tool format | tok/solved | SQL reg pass^k |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
        al_row,
        qv_row,
        "",
        evaluate.table([r_tool, r_sql]),
        "",
    ]
    md = "\n".join(lines)
    _save_bonus_md(md, "bonus_qv_target", backup_root=backup_root)
    print("\n" + md)
    return summary


# =============================================================================
# Bonus 3 (+5 pts): Train both contracts (--contracts tool sql) + OOD regression
# =============================================================================
def _build_ood_orders_bench(n: int = 40, seed: int = 2026) -> Path:
    """Create a deterministic, held-out OOD benchmark (Vietnamese chat order → JSON extraction).

    Zero overlap with LogiX-VN tool-call or text-to-SQL contracts: different domain, different
    output schema, no tools, no SQL. Used as an untrained regression probe when BOTH LogiX
    contracts are trained.
    """
    BONUS_DIR.mkdir(parents=True, exist_ok=True)
    out = BONUS_DIR / "ood_orders_bench.jsonl"
    system = (
        'Trích đơn hàng từ tin nhắn thành đúng một JSON: {"san_pham": str, "so_luong": int, '
        '"tinh": str, "giao_nhanh": bool}. Chỉ trả về JSON, không giải thích.'
    )
    products = ["áo thun", "nồi chiên", "bình giữ nhiệt", "tai nghe", "ốp lưng", "sạc dự phòng", "giày chạy", "balo"]
    provinces = ["Hà Nội", "Đà Nẵng", "Cần Thơ", "Huế", "Hải Phòng", "Nha Trang", "Vinh", "Đà Lạt"]
    num_words = {1: "một", 2: "hai", 3: "ba", 4: "bốn", 5: "năm"}
    templates = [
        "shop ơi lấy cho mình {n} {p}, ship về {t} {f}",
        "cho e đặt {n} cái {p} nha, địa chỉ {t}. {f}",
        "{p} còn hàng ko ạ? mình lấy {n}, gửi {t} {f}",
        "đặt hàng: {p} x{n} - giao {t} - {f}",
        "mình ở {t}, muốn mua {n} {p}. {f}",
        "Chị ơi em lấy {n} {p} màu bất kỳ, nhận ở {t} {f}",
    ]
    fast_phrases = ["cần gấp trong ngày", "giao hỏa tốc giúp mình", "ship nhanh nha"]
    slow_phrases = ["không vội", "giao thường là được", "ship bình thường"]

    rng = random.Random(seed)
    with open(out, "w", encoding="utf-8") as f:
        for i in range(n):
            ti = i % len(templates)
            qty, prod, prov = rng.randint(1, 5), rng.choice(products), rng.choice(provinces)
            fast = rng.random() < 0.45
            qtxt = num_words[qty] if rng.random() < 0.3 else str(qty)
            msg = templates[ti].format(n=qtxt, p=prod, t=prov, f=rng.choice(fast_phrases if fast else slow_phrases)).strip()
            ref = {"san_pham": prod, "so_luong": qty, "tinh": prov, "giao_nhanh": fast}
            f.write(json.dumps({
                "id": f"ood-{i:04d}", "group": f"ood-tpl{ti}-{prod}",
                "system": system, "prompt": msg, "reference": ref, "scorer": "json",
            }, ensure_ascii=False) + "\n")
    return out


def run_dual_contract(a) -> dict:
    banner("BONUS 3 (+5đ) · Train cả hai contract (--contracts tool sql) + đo OOD regression")
    backup_root = Path(a.backup_dir) if a.backup_dir else None
    out_dir = ROOT / a.dual_out
    if a.skip_train and (out_dir / "adapter_config.json").exists():
        print(f"Bỏ qua train: dùng adapter có sẵn tại {out_dir}")
        dual_meta = _load_json(out_dir / "train_meta.json")
    else:
        cfg = Config(
            contracts=("tool", "sql"),
            r=16,
            alpha=32,
            lr=a.lr,
            epochs=a.epochs,
            target_modules="all-linear",
            out=a.dual_out,
            batch_size=a.train_batch,
        )
        dual_meta = train(cfg)
        _free_gpu()

    dev_tool = _pick_dev("tool", limit=a.limit)
    dev_sql = _pick_dev("sql", limit=a.limit)
    ood_path = _build_ood_orders_bench(n=a.ood_n, seed=2026)
    _backup_file(ood_path, backup_root, "results/bonus")
    ood_bench = custom.Bench(str(ood_path), default_scorer="json")

    # Verify 0 overlap between LogiX training pool and OOD regression benchmark
    pool, _ = data.load_pool()
    logix_train_wrapped = [{"messages": [{"role": "user", "content": p["user"]}], "group": p["task_id"]} for p in pool]
    ood_overlap = custom.overlap(logix_train_wrapped, ood_bench.items)
    print(f"OOD regression benchmark: {len(ood_bench.items)} items · overlap with LogiX train = {ood_overlap}")

    # 1. Base model on sql·zero + OOD orders·zero
    base = HFBackend()
    banner("eval base · sql · zero (baseline cho dual-contract)")
    r_base_sql_zero = evaluate.run(base, dev_sql, "sql", mode="zero", k=a.k, temperature=a.temperature,
                                   batch_size=a.batch, label="live")
    r_base_sql_zero["name"] = "base-sql-zero"
    _save_bonus(r_base_sql_zero, "base-sql-zero", backup_root=backup_root)

    banner("eval base · OOD orders JSON · zero (untrained regression baseline)")
    r_base_ood = custom.evaluate(base, ood_bench, ood_bench.items, mode="zero", k=a.k, temperature=a.temperature,
                                 batch_size=a.batch, max_new_tokens=160, label="live")
    r_base_ood["name"] = "base-ood-orders-zero"
    _save_bonus(r_base_ood, "base-ood-orders-zero", backup_root=backup_root)
    del base
    _free_gpu()

    # 2. Single-contract adapter (tool-only) on OOD orders·zero (optional extra comparison)
    r_single_ood = None
    if (ROOT / a.adapter / "adapter_config.json").exists():
        ad_single = HFBackend(adapter=str(ROOT / a.adapter))
        banner("eval adapted-tool (single contract) · OOD orders JSON · zero")
        r_single_ood = custom.evaluate(ad_single, ood_bench, ood_bench.items, mode="zero", k=a.k,
                                       temperature=a.temperature, batch_size=a.batch, max_new_tokens=160, label="live")
        r_single_ood.update(name="adapted-tool-ood-orders-zero", adapter=a.adapter, adapter_origin="student",
                            evaluation="live")
        _save_bonus(r_single_ood, "adapted-tool-ood-orders-zero", backup_root=backup_root)
        del ad_single
        _free_gpu()

    # 3. Dual-contract adapter (tool + sql) on tool·zero, sql·zero, sql·few, and OOD orders·zero
    ad_dual = HFBackend(adapter=str(out_dir))
    banner("eval adapted-tool-sql · tool · zero")
    r_dual_tool = evaluate.run(ad_dual, dev_tool, "tool", mode="zero", k=a.k, temperature=a.temperature,
                               batch_size=a.batch, label="live")
    r_dual_tool.update(name="adapted-dual-tool-zero", adapter=a.dual_out, adapter_origin="student", evaluation="live")
    _save_bonus(r_dual_tool, "adapted-dual-tool-zero", backup_root=backup_root)

    banner("eval adapted-tool-sql · sql · zero")
    r_dual_sql_zero = evaluate.run(ad_dual, dev_sql, "sql", mode="zero", k=a.k, temperature=a.temperature,
                                   batch_size=a.batch, label="live")
    r_dual_sql_zero.update(name="adapted-dual-sql-zero", adapter=a.dual_out, adapter_origin="student", evaluation="live")
    _save_bonus(r_dual_sql_zero, "adapted-dual-sql-zero", backup_root=backup_root)

    banner("eval adapted-tool-sql · sql · few")
    r_dual_sql_few = evaluate.run(ad_dual, dev_sql, "sql", mode="few", k=a.k, temperature=a.temperature,
                                  batch_size=a.batch, label="live")
    r_dual_sql_few.update(name="adapted-dual-sql-few", adapter=a.dual_out, adapter_origin="student", evaluation="live")
    _save_bonus(r_dual_sql_few, "adapted-dual-sql-few", backup_root=backup_root)

    banner("eval adapted-tool-sql · OOD orders JSON · zero (untrained regression check)")
    r_dual_ood = custom.evaluate(ad_dual, ood_bench, ood_bench.items, mode="zero", k=a.k, temperature=a.temperature,
                                 batch_size=a.batch, max_new_tokens=160, label="live")
    r_dual_ood.update(name="adapted-dual-ood-orders-zero", adapter=a.dual_out, adapter_origin="student",
                      evaluation="live")
    _save_bonus(r_dual_ood, "adapted-dual-ood-orders-zero", backup_root=backup_root)
    del ad_dual
    _free_gpu()

    base_cmp = _load_json(ROOT / "results" / "compare.json")
    single_tool = _load_json(ROOT / "results" / "adapted-tool-zero.json")
    single_sql = _load_json(ROOT / "results" / "adapted-sql-few.json")
    base_sql_few = _load_json(ROOT / "results" / "base-sql-few.json")

    summary = {
        "experiment": "dual_contract_tool_sql",
        "adapter": a.dual_out,
        "k": a.k,
        "temperature": a.temperature,
        "train_meta": {
            "rows": dual_meta["dataset"]["rows"] if dual_meta else None,
            "supervised_share": dual_meta["dataset"]["supervised_share"] if dual_meta else None,
            "trainable_params": dual_meta["trainable_params"] if dual_meta else None,
            "wall_s": dual_meta["wall_s"] if dual_meta else None,
        },
        "contract_a_tool": {
            "base_best_pass_k": base_cmp["pass_k"]["base_best"] if base_cmp else None,
            "single_tool_adapter_pass_k": single_tool["pass_k"] if single_tool else None,
            "dual_adapter_pass_k": r_dual_tool["pass_k"],
            "dual_adapter_pass1": r_dual_tool["pass1"],
            "dual_adapter_format": r_dual_tool["format"],
            "dual_adapter_tokens_per_solved": r_dual_tool["tokens_per_solved"],
            "delta_dual_minus_single": round(r_dual_tool["pass_k"] - single_tool["pass_k"], 4) if single_tool else None,
        },
        "contract_b_sql": {
            "base_zero_pass_k": r_base_sql_zero["pass_k"],
            "base_few_pass_k": base_sql_few["pass_k"] if base_sql_few else None,
            "single_tool_adapter_few_pass_k": single_sql["pass_k"] if single_sql else None,
            "dual_adapter_zero_pass_k": r_dual_sql_zero["pass_k"],
            "dual_adapter_zero_pass1": r_dual_sql_zero["pass1"],
            "dual_adapter_zero_tokens_per_solved": r_dual_sql_zero["tokens_per_solved"],
            "dual_adapter_few_pass_k": r_dual_sql_few["pass_k"],
            "dual_adapter_few_pass1": r_dual_sql_few["pass1"],
            "dual_adapter_few_tokens_per_solved": r_dual_sql_few["tokens_per_solved"],
        },
        "ood_regression_orders_json": {
            "bench": str(ood_path.relative_to(ROOT)),
            "n_items": len(ood_bench.items),
            "overlap_with_logix_train": ood_overlap,
            "base_zero_pass_k": r_base_ood["pass_k"],
            "base_zero_pass1": r_base_ood["pass1"],
            "single_tool_zero_pass_k": r_single_ood["pass_k"] if r_single_ood else None,
            "single_tool_zero_pass1": r_single_ood["pass1"] if r_single_ood else None,
            "dual_zero_pass_k": r_dual_ood["pass_k"],
            "dual_zero_pass1": r_dual_ood["pass1"],
            "delta_dual_minus_base_pass_k": round(r_dual_ood["pass_k"] - r_base_ood["pass_k"], 4),
            "delta_dual_minus_base_pass1": round(r_dual_ood["pass1"] - r_base_ood["pass1"], 4),
        },
    }
    _save_bonus(summary, "bonus_dual_contract", backup_root=backup_root)

    all_rows = [r_base_sql_zero, r_dual_tool, r_dual_sql_zero, r_dual_sql_few, r_base_ood] + (
        [r_single_ood] if r_single_ood else []
    ) + [r_dual_ood]
    ca, cb, ood = summary["contract_a_tool"], summary["contract_b_sql"], summary["ood_regression_orders_json"]
    single_ood_cell = (
        f"{ood['single_tool_zero_pass_k']:.2f} / {ood['single_tool_zero_pass1']:.2f}"
        if ood["single_tool_zero_pass_k"] is not None
        else "—"
    )
    lines = [
        "# Bonus 3 (+5đ) · Train cả hai contract (`--contracts tool sql`) & OOD Regression",
        "",
        f"Training rows: **{summary['train_meta']['rows']}** · wall time: **{(summary['train_meta']['wall_s'] or 0) / 60:.1f} phút**.",
        "",
        "## So sánh trên 2 contract được train + 1 benchmark OOD chưa train",
        "",
        "| Benchmark | base | adapted (chỉ `tool`) | adapted (`tool + sql`) |",
        "|---|---:|---:|---:|",
        f"| **Contract A · tool** (zero, pass^k) | {_fmt(ca['base_best_pass_k'])} (best prompt) | "
        f"{_fmt(ca['single_tool_adapter_pass_k'])} | **{_fmt(ca['dual_adapter_pass_k'])}** |",
        f"| **Contract B · sql** (zero, pass^k) | {_fmt(cb['base_zero_pass_k'])} | — | **{_fmt(cb['dual_adapter_zero_pass_k'])}** |",
        f"| **Contract B · sql** (few, pass^k) | {_fmt(cb['base_few_pass_k'])} | "
        f"{_fmt(cb['single_tool_adapter_few_pass_k'])} | **{_fmt(cb['dual_adapter_few_pass_k'])}** |",
        f"| **OOD Regression · orders JSON** ({ood['n_items']} item, zero, pass^k / pass^1) | "
        f"{_fmt(ood['base_zero_pass_k'])} / {_fmt(ood['base_zero_pass1'])} | "
        f"{single_ood_cell} | "
        f"**{_fmt(ood['dual_zero_pass_k'])} / {_fmt(ood['dual_zero_pass1'])}** (Δ pass^k = {_fmt(ood['delta_dual_minus_base_pass_k'], '+.2f')}) |",
        "",
        "## Bảng chi tiết các lượt chạy",
        "",
        evaluate.table(all_rows),
        "",
    ]
    md = "\n".join(lines)
    _save_bonus_md(md, "bonus_dual_contract", backup_root=backup_root)
    print("\n" + md)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["no-template-kwargs", "qv-target", "dual-contract", "all"])
    ap.add_argument("--adapter", default="adapters/n21-lora", help="main single-contract adapter")
    ap.add_argument("--qv-out", default="adapters/bonus-qv-r70")
    ap.add_argument("--dual-out", default="adapters/bonus-tool-sql")
    ap.add_argument("--qv-r", type=int, default=70)
    ap.add_argument("--qv-alpha", type=int, default=140, help="2 * r so α/r = 2.0 matches r=16, α=32")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--batch", type=int, default=8, help="eval batch size (8 fits comfortably on T4 15GB in fp32)")
    ap.add_argument("--train-batch", type=int, help="per-device training batch size (default 2 on CUDA)")
    ap.add_argument("--limit", type=int, help="optional dev task cap (leave unset for full 60 dev tasks)")
    ap.add_argument("--quants", nargs="+", default=["Q8_0", "Q4_K_M"])
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--ctx", type=int, default=16384, help="llama-server context size across -np slots")
    ap.add_argument("--parallel", type=int, default=8, help="llama-server -np slots & ServerBackend workers")
    ap.add_argument("--no-flash-attn", action="store_true", help="disable -fa on")
    ap.add_argument("--force", action="store_true", help="ignore cached per-file bonus results and rerun")
    ap.add_argument("--backup-dir", help="optional backup folder (e.g. Google Drive) synced after each file")
    ap.add_argument("--server-cache-dir", help="optional cache folder for compiled sm_75 llama-server binary")
    ap.add_argument("--ood-n", type=int, default=40, help="number of held-out OOD order-extraction items")
    ap.add_argument("--skip-train", action="store_true", help="reuse existing bonus adapter if present")
    a = ap.parse_args()

    if a.exp in ("no-template-kwargs", "all"):
        run_no_template_kwargs(a)
    if a.exp in ("qv-target", "all"):
        run_qv_target(a)
    if a.exp in ("dual-contract", "all"):
        run_dual_contract(a)


if __name__ == "__main__":
    main()
