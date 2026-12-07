"""Merge the adapter, convert to GGUF, quantise, and serve with llama-server.

  merged = base + (alpha / r) · B·A        (peft: merge_and_unload)
  convert_hf_to_gguf.py  → model-f16.gguf  (weights + tokenizer + the chat template, in one file)
  llama-quantize         → model-Q8_0.gguf, model-Q4_K_M.gguf
  llama-server --jinja   → applies the template stored in the GGUF; the lab re-runs the dev slice on it

Why re-evaluate after export: quantisation changes the weights, and the GGUF carries its OWN copy of the
chat template. Either can break the contract without any error, so the exported file is a new model
until the dev slice says otherwise.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from .data import ROOT

LLAMA_TAG = "b12977"   # one pinned llama.cpp build for convert + quantize + serve (Homebrew 1.1.1 = build 12977)


def merge(adapter_dir: str, out_dir: str, model_id: str = "Qwen/Qwen3-0.6B") -> Path:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16)
    model = PeftModel.from_pretrained(base, str(ROOT / adapter_dir)).merge_and_unload()
    out = ROOT / out_dir
    model.save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(model_id).save_pretrained(out)
    print(f"merged → {out}")
    return out


def _env_with_lib(binary: str | Path) -> dict[str, str]:
    env = dict(os.environ)
    bin_dir = str(Path(binary).resolve().parent)
    cur = env.get("LD_LIBRARY_PATH", "")
    if bin_dir not in cur.split(os.pathsep):
        env["LD_LIBRARY_PATH"] = bin_dir + (os.pathsep + cur if cur else "")
    return env


def llama_tools() -> dict:
    """Find convert_hf_to_gguf.py, llama-quantize and llama-server; prefer local sm_75 CUDA build if present."""
    custom_srv = ROOT / ".llama-bin-sm75" / "llama-server"
    found = {
        "quantize": shutil.which("llama-quantize"),
        "server": str(custom_srv) if custom_srv.exists() else shutil.which("llama-server"),
    }
    if not found["quantize"] or not found["server"]:
        bin_dir = ROOT / ".llama-bin"
        if bin_dir.exists():
            exe = {p.name: str(p) for p in bin_dir.rglob("llama-*") if p.is_file()}
            found["quantize"] = found["quantize"] or exe.get("llama-quantize")
            found["server"] = found["server"] or exe.get("llama-server")
    src = Path(os.environ.get("LLAMA_CPP_DIR", ROOT / ".llama.cpp"))
    conv = src / "convert_hf_to_gguf.py"
    found["convert"] = str(conv) if conv.exists() else None
    found["src"] = str(src)
    return found


def fetch_converter(dest: Path | None = None) -> Path:
    """Sparse-clone only the converter + gguf-py at the pinned tag (~30 MB)."""
    dest = dest or ROOT / ".llama.cpp"
    if (dest / "convert_hf_to_gguf.py").exists():
        return dest
    subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", LLAMA_TAG, "--filter=blob:none", "--sparse",
                    "https://github.com/ggml-org/llama.cpp.git", str(dest)], check=True)
    subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", "--no-cone", "/convert_hf_to_gguf.py",
                    "/gguf-py/", "/conversion/"], check=True)
    return dest


def fetch_binaries() -> dict:
    """Linux/Colab: download the prebuilt build of the pinned tag (no compile)."""
    if platform.system() != "Linux":
        raise RuntimeError("on macOS: `brew install llama.cpp` (ships llama-quantize and llama-server)")
    dest = ROOT / ".llama-bin"
    if not list(dest.rglob("llama-server")):
        dest.mkdir(exist_ok=True)
        # GPU box (Colab T4): the CUDA build, so -ngl 99 serves on the GPU; otherwise the CPU build.
        flavour = "ubuntu-cuda-12.8-x64" if shutil.which("nvidia-smi") else "ubuntu-x64"
        url = (f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/"
               f"llama-{LLAMA_TAG}-bin-{flavour}.tar.gz")      # release assets are .tar.gz (checked for b12977)
        tgz = dest / "llama.tar.gz"
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, tgz)
        subprocess.run(["tar", "-xzf", str(tgz), "-C", str(dest)], check=True)
    exe = {p.name: str(p) for p in dest.rglob("llama-*") if p.is_file()}
    for p in exe.values():
        os.chmod(p, 0o755)
    return {"quantize": exe.get("llama-quantize"), "server": exe.get("llama-server")}


def server_has_cuda(binary: str | Path) -> tuple[bool, str]:
    """Check `llama-server --list-devices` to verify CUDA0 is actually visible (no silent CPU fallback)."""
    try:
        r = subprocess.run([str(binary), "--list-devices"], capture_output=True, text=True,
                           env=_env_with_lib(binary), timeout=30)
        out = ((r.stdout or "") + "\n" + (r.stderr or "")).strip()
        return (r.returncode == 0 and "CUDA0" in out), out
    except Exception as e:
        return False, str(e)


def build_cuda_server(dest: Path | None = None, arch: str = "75", cache_dir: Path | None = None) -> str:
    """Build only `llama-server` at pinned tag LLAMA_TAG for Colab T4 (sm_75) and cache it if cache_dir is set."""
    dest = dest or ROOT / ".llama-bin-sm75"
    dest.mkdir(parents=True, exist_ok=True)
    local_bin = dest / "llama-server"

    # 1. Reuse existing local sm_75 binary if CUDA0 works
    if local_bin.exists():
        os.chmod(local_bin, 0o755)
        ok, out = server_has_cuda(local_bin)
        if ok:
            print(f"[llama-server sm_{arch}] Tái sử dụng binary local: {local_bin}")
            return str(local_bin)

    # 2. Restore from Drive cache if available
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cached_bin = cache_dir / "llama-server"
        if cached_bin.exists():
            print(f"[llama-server sm_{arch}] Khôi phục binary từ cache: {cache_dir}")
            for p in cache_dir.iterdir():
                if p.is_file():
                    shutil.copy2(p, dest / p.name)
            os.chmod(local_bin, 0o755)
            ok, out = server_has_cuda(local_bin)
            if ok:
                print(f"[llama-server sm_{arch}] Cache CUDA0 OK:\n{out}")
                return str(local_bin)
            print(f"⚠ Binary từ cache không nhận CUDA0 ({out[:200]}), sẽ build lại...")

    # 3. Compile only llama-server from exact tag b12977 against Colab's native CUDA toolkit
    src_dir = ROOT / ".llama.cpp-build"
    if not src_dir.exists():
        print(f"[llama-server sm_{arch}] Cloning llama.cpp tag {LLAMA_TAG}...")
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--branch", LLAMA_TAG,
                        "https://github.com/ggml-org/llama.cpp.git", str(src_dir)], check=True)
    build_dir = src_dir / "build"
    cmake_cmd = [
        "cmake", "-S", str(src_dir), "-B", str(build_dir),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBUILD_SHARED_LIBS=OFF",
        "-DGGML_CUDA=ON",
        f"-DCMAKE_CUDA_ARCHITECTURES={arch}",
        "-DGGML_CUDA_FA_ALL_QUANTS=OFF",
        "-DLLAMA_BUILD_SERVER=ON",
        "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=OFF",
        "-DLLAMA_CURL=OFF",
    ]
    if shutil.which("ninja"):
        cmake_cmd += ["-G", "Ninja"]
    print("$", " ".join(cmake_cmd))
    subprocess.run(cmake_cmd, check=True)

    jobs = str(max(2, os.cpu_count() or 2))
    build_cmd = ["cmake", "--build", str(build_dir), "--target", "llama-server", "-j", jobs]
    print("$", " ".join(build_cmd))
    t0 = time.time()
    subprocess.run(build_cmd, check=True)
    print(f"[llama-server sm_{arch}] Build xong trong {(time.time() - t0) / 60:.1f} phút")

    built = next((p for p in build_dir.rglob("llama-server") if p.is_file() and os.access(p, os.X_OK)), None)
    if built is None:
        raise RuntimeError(f"Không tìm thấy binary llama-server sau khi build trong {build_dir}")
    shutil.copy2(built, local_bin)
    os.chmod(local_bin, 0o755)
    for so in built.parent.glob("*.so*"):
        if so.is_file():
            shutil.copy2(so, dest / so.name)

    ok, out = server_has_cuda(local_bin)
    print(f"[llama-server sm_{arch}] --list-devices:\n{out}")
    if not ok:
        raise RuntimeError(f"Binary vừa build không nhận CUDA0:\n{out}")

    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        for p in dest.iterdir():
            if p.is_file():
                shutil.copy2(p, cache_dir / p.name)
        print(f"[llama-server sm_{arch}] Đã cache binary lên {cache_dir}")

    shutil.rmtree(src_dir, ignore_errors=True)
    return str(local_bin)


def ensure_gpu_server(tools: dict, cache_dir: Path | None = None, arch: str = "75") -> str:
    """Verify llama-server sees CUDA0 on NVIDIA Linux boxes; auto-build tag b12977 for sm_75 if mismatched."""
    srv = tools.get("server")
    if platform.system() != "Linux" or not shutil.which("nvidia-smi"):
        return srv
    if srv:
        ok, out = server_has_cuda(srv)
        if ok:
            print(f"[GPU check] llama-server nhận CUDA0 ({srv}):\n" +
                  "\n".join(line for line in out.splitlines() if "CUDA" in line or "Available" in line))
            return srv
        print(f"⚠ Prebuilt llama-server ({srv}) KHÔNG nhận CUDA0 (thường do lệch CUDA 12.8 với driver Colab T4).")
        if out:
            print("  --list-devices:", out[:300])
    built = build_cuda_server(arch=arch, cache_dir=cache_dir)
    tools["server"] = built
    return built


def convert(merged_dir: Path, out_gguf: Path, src: Path) -> Path:
    cmd = [sys.executable, str(src / "convert_hf_to_gguf.py"), str(merged_dir), "--outfile", str(out_gguf),
           "--outtype", "f16"]
    env = dict(os.environ, PYTHONPATH=str(src / "gguf-py") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    print("$", " ".join(cmd[1:]))
    subprocess.run(cmd, check=True, env=env)
    return out_gguf


def quantize(binary: str, src_gguf: Path, qtype: str) -> Path:
    out = src_gguf.with_name(src_gguf.name.replace("-f16", f"-{qtype}"))
    print(f"$ llama-quantize {src_gguf.name} {out.name} {qtype}")
    subprocess.run([binary, str(src_gguf), str(out), qtype], check=True, stdout=subprocess.DEVNULL,
                   env=_env_with_lib(binary))
    return out


class Server:
    """Context manager: start llama-server on a GGUF, wait until healthy, print GPU offload info, stop on exit."""

    def __init__(self, binary: str, gguf: Path, port: int = 8090, ctx: int = 16384, gpu_layers: int | None = None,
                 parallel: int = 8, flash_attn: bool = True):
        # -np 8 slots share -c 16384 (2048 tokens/slot: ample for 6-step LogiX episodes) + Flash Attention
        self.binary = binary
        self.gpu_layers = gpu_layers
        self.cmd = [binary, "-m", str(gguf), "--port", str(port), "--jinja",
                    "-c", str(ctx), "-np", str(parallel)]
        if flash_attn:
            self.cmd += ["-fa", "on"]
        if gpu_layers is not None:
            self.cmd += ["-ngl", str(gpu_layers)]
        self.url = f"http://127.0.0.1:{port}"
        self.log_path = ROOT / "out" / "llama-server.log"

    def __enter__(self):
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        # logs go to a file, not a pipe: an undrained pipe fills up and freezes the server mid-run
        self.log = open(self.log_path, "wb")
        self.proc = subprocess.Popen(self.cmd, stdout=self.log, stderr=subprocess.STDOUT,
                                     env=_env_with_lib(self.binary))
        for _ in range(240):
            if self.proc.poll() is not None:
                self.log.flush()
                tail = self.log_path.read_bytes().decode(errors="replace")[-1200:]
                raise RuntimeError("llama-server exited: " + tail)
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                    if json.loads(r.read()).get("status") == "ok":
                        self._print_gpu_status()
                        return self
            except OSError:
                pass
            time.sleep(0.5)
        raise RuntimeError("llama-server did not become healthy in 120 s")

    def _print_gpu_status(self) -> None:
        self.log.flush()
        text = self.log_path.read_bytes().decode(errors="replace")
        shown = []
        for line in text.splitlines():
            low = line.lower()
            if any(k in low for k in ("offloaded", "using device", "ggml_cuda_init", "flash_attn", "cuda0")):
                shown.append(line.strip())
        if shown:
            print("  [llama-server]", "\n  [llama-server] ".join(shown[-6:]), flush=True)
        offload_lines = [l for l in shown if "offloaded" in l.lower()]
        if self.gpu_layers and (not offload_lines or any("offloaded 0/" in l.lower() for l in offload_lines)):
            print("  ⚠ CẢNH BÁO: llama-server KHÔNG offload layer nào lên GPU! Kiểm tra out/llama-server.log.", flush=True)

    def __exit__(self, *a):
        self.log.close()
        self.proc.terminate()
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def gguf_template(gguf: Path, src: Path | None = None) -> str | None:
    """Read the chat template stored inside the GGUF (the one llama-server will use with --jinja)."""
    if src is not None and (src / "gguf-py").exists():
        sys.path.insert(0, str(src / "gguf-py"))
    from gguf import GGUFReader
    r = GGUFReader(str(gguf))
    f = r.fields.get("tokenizer.chat_template")
    if f is None:
        return None
    return bytes(f.parts[f.data[0]]).decode("utf-8")
