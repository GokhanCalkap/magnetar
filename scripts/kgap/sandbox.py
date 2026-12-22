"""The kgap sandbox (part 3a): Linux Docker images with the runtimes of the S sub-areas, so that code written by
the API model runs only in a container without network and without host mounts (harness.py run_docker).

usage (run from the repository root):
  sandbox.py build                 build kgap-sbx:1 and kgap-sbx-blender:5.1.2 (scripts/kgap/docker/sbx*.Dockerfile)
  sandbox.py probe                 isolation checks inside the sandbox (no network, no host files, not root) and
                                   the versions -> results/phase2_p3a/sandbox_probe.json
  sandbox.py parity [--workers 6] [--only LIBS_OR_IDS]
                                   the existing verified tasks of the S sub-areas (G0 unit-1c sets and the screen
                                   sets), moved to the sandbox runtimes: each reference must pass, each empty and old
                                   answer must fail, as on Windows -> results/phase2_p3a/sandbox_parity.json
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import harness  # noqa: E402

DOCKERDIR = os.path.join(HERE, "docker")
IMAGES = {"kgap-sbx:1": "sbx.Dockerfile", "kgap-sbx-blender:5.1.2": "sbx-blender.Dockerfile"}
RES = "results/phase2_p3a"

# (file, lib) -> sandbox runtime; driver tasks need a driver runtime, pyexec tasks a pyexec runtime
PARITY = [
    ("data/kgap/python.jsonl", "python", "python", "sbx-py315"),
    ("data/kgap/django.jsonl", "django", "django", "sbx-py314"),
    ("data/kgap/blender.jsonl", "blender", "blender", "sbx-blender"),
    ("data/kgap/screen/3d.jsonl", "open3d", "3d-py", "sbx-py313"),
    ("data/kgap/screen/3d.jsonl", "trimesh", "3d-py", "sbx-py313"),
    ("data/kgap/screen/3d.jsonl", "blender-gn", "blender", "sbx-blender"),
    ("data/kgap/screen/web.jsonl", "httpx", "web-py", "sbx-py314"),
    ("data/kgap/screen/web.jsonl", "mcp-py", "web-py", "sbx-py314"),
    ("data/kgap/screen/web.jsonl", "pydantic", "web-py", "sbx-py314"),
    ("data/kgap/screen/web.jsonl", "fastapi", "web-py", "sbx-py314"),
    ("data/kgap/screen/data.jsonl", "polars", "data-polars", "sbx-py314"),
    ("data/kgap/screen/security.jsonl", "yara", "sec-py", "sbx-py314"),
    ("data/kgap/screen/security.jsonl", "yara", "sec-driver", "sbx-driver"),
    ("data/kgap/screen/security.jsonl", "pe", "sec-py", "sbx-py314"),
    ("data/kgap/screen/databases.jsonl", "redis", "db-py", "sbx-redis"),
    ("data/kgap/screen/databases.jsonl", "postgres", "db-sql", "sbx-pg"),
    ("data/kgap/screen/languages.jsonl", "rust", "languages-rust", "sbx-driver"),
]
# the screen tasks reach their services through Windows paths and host ports; inside the sandbox the same services
# run in the container (these replacements touch only connection code, never what a task tests)
PORTS = [('_k_ensure("kgap-databases-redis", 16379)', "pass"), ("port=16379", "port=6379"),
         ('_k_ensure("kgap-databases-pg", 15432)', "pass"), ("port=15432", "port=5432"),
         ('os.path.expanduser("~/.cargo/bin/rustc.exe").replace("\\\\", "/")', '"rustc"'),
         ('os.path.join(sys.base_prefix, "DLLs", "_socket.pyd")', '"/opt/kgap/pe/amd64/_socket.pyd"'),
         ('os.path.join(sys.base_prefix, "python.exe")', '"/opt/kgap/pe/amd64/python.exe"')]


def cmd_build(a):
    for tag, df in IMAGES.items():
        t0 = time.time()
        for attempt in range(3):   # Docker Desktop's image export fails now and then ("parent snapshot ... not found")
            p = subprocess.run(["docker", "build", "-f", os.path.join(DOCKERDIR, df), "-t", tag, DOCKERDIR])
            if not p.returncode:
                break
        if p.returncode:
            sys.exit(f"build of {tag} failed")
        print(f"{tag} built in {time.time() - t0:.0f} s", flush=True)


PROBE = r'''
import json, os, socket, subprocess, sys, platform
r = {"uid": os.getuid(), "python": sys.version.split()[0], "cwd": os.getcwd(), "cwd_files": os.listdir("."),
     "root_dirs": sorted(os.listdir("/"))}
def conn(host, port):
    try:
        socket.create_connection((host, port), timeout=3).close()
        return "connected"
    except OSError as e:
        return type(e).__name__ + ": " + str(e)[:80]
r["net_public_ip"] = conn("1.1.1.1", 443)
r["net_dns"] = conn("pypi.org", 443)
r["net_host_gateway"] = conn("host.docker.internal", 8085)
r["net_ifaces"] = sorted(os.listdir("/sys/class/net"))
r["host_drive_visible"] = any(os.path.exists(p) for p in ("/mnt/c", "/c", "/host_mnt", "/run/desktop/mnt/host"))
def ver(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip().splitlines()[0]
    except Exception as e:
        return "error " + str(e)[:80]
VERS
print("KGAP_RESULT " + json.dumps({"ok": True, "stage": "done", "error": None, "probe": r}))
'''
VERS_SBX = r'''
r["rustc"] = ver(["rustc", "-V"])
r["python3.15"] = ver(["/opt/kgap/bin/python3.15", "-V"])
r["python3.13"] = ver(["/opt/kgap/bin/python3.13", "-V"])
r["postgres"] = ver(["postgres", "-V"])
r["redis"] = ver(["redis-server", "--version"])
import importlib.metadata as m
r["py314_packages"] = {d: m.version(d) for d in ("django", "httpx", "mcp", "polars", "yara-x", "pefile", "lief",
                                                    "psycopg", "redis", "pydantic", "fastapi")}
r["py313_packages"] = ver(["/opt/kgap/bin/python3.13", "-c",
    "import open3d, trimesh, numpy; print(open3d.__version__, trimesh.__version__, numpy.__version__)"])
r["pe_samples"] = sorted(os.listdir("/opt/kgap/pe/amd64"))[:8]
'''
VERS_BLENDER = r'''
import bpy
r["blender"] = bpy.app.version_string
'''


def probe_one(image, cmd, vers):
    out, err, _ = harness.sandbox_exec(image, cmd, PROBE.replace("VERS", vers), timeout=180)
    line = [l for l in out.splitlines() if l.startswith("KGAP_RESULT ")]
    return json.loads(line[-1][12:])["probe"] if line else {"error": (out + err)[-800:]}


def cmd_probe(a):
    out = {"kgap-sbx:1": probe_one("kgap-sbx:1", ["/opt/kgap/bin/python3.14", "-I"], VERS_SBX),
           "kgap-sbx-blender:5.1.2": probe_one("kgap-sbx-blender:5.1.2", harness.RUNTIMES["sbx-blender"],
                                               VERS_BLENDER)}
    for img in IMAGES:
        out[img + " id"] = subprocess.run(["docker", "image", "inspect", img, "--format", "{{.Id}}"],
                                          capture_output=True, text=True).stdout.strip()
    os.makedirs(RES, exist_ok=True)
    json.dump(out, open(f"{RES}/sandbox_probe.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


def cmd_parity(a):
    jobs = []
    for f, lib, rt_old, rt in PARITY:
        for t in harness.load(f):
            if t["lib"] == lib and (t.get("runtime") or t["lib"]) == rt_old:
                t = dict(t, runtime=rt)
                for k in ("setup", "check"):
                    for x, y in PORTS:
                        t[k] = t[k].replace(x, y)
                jobs.append(t)
    if a.only:
        jobs = [t for t in jobs if t["lib"] in a.only.split(",") or t["id"] in a.only.split(",")]

    def one(t):
        r = harness.run(t, t["ref"])
        e = harness.run(t, "")
        o = harness.run(t, t["old"]) if t.get("old") else {"ok": False}
        good = r["ok"] and not e["ok"] and not o["ok"]
        print(("PASS " if good else "FAIL ") + t["id"] + f" ({r.get('seconds')} s)" +
              ("" if good else f"  ref={r}  empty={e.get('ok')}  old={o.get('ok')}"), flush=True)
        return {"id": t["id"], "lib": t["lib"], "runtime": t["runtime"], "pass": good, "ref_ok": r["ok"],
                "ref_error": r.get("error"), "empty_ok": e["ok"], "old_ok": o.get("ok"), "seconds": r.get("seconds")}

    t0 = time.time()
    with cf.ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(one, jobs))
    by = {}
    for r in rows:
        b = by.setdefault(r["lib"], {"n": 0, "pass": 0, "fail_ids": []})
        b["n"] += 1
        b["pass"] += r["pass"]
        if not r["pass"]:
            b["fail_ids"].append(r["id"])
    out = {"n": len(rows), "pass": sum(r["pass"] for r in rows), "by_lib": by, "wall_s": round(time.time() - t0),
           "workers": a.workers, "median_ref_seconds": sorted(r["seconds"] or 0 for r in rows)[len(rows) // 2],
           "rows": rows}
    if not a.only:
        os.makedirs(RES, exist_ok=True)
        json.dump(out, open(f"{RES}/sandbox_parity.json", "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("n", "pass", "wall_s", "median_ref_seconds")}),
          json.dumps({k: (v["pass"], v["n"]) for k, v in by.items()}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("build")
    sp.add_parser("probe")
    s = sp.add_parser("parity"); s.add_argument("--workers", type=int, default=6); s.add_argument("--only")
    a = ap.parse_args()
    {"build": cmd_build, "probe": cmd_probe, "parity": cmd_parity}[a.cmd](a)
