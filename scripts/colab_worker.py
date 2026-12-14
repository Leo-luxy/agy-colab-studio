#!/usr/bin/env python3
"""
Colab Studio 后端工作器（供 Node MCP Server 调度）。

基于官方 `google-colab-cli`（`colab_cli`）与系统 `colab` 可执行文件，提供：
1. preflight：非交互式读取账号、CU 余额、耗速、可用加速器、活跃会话及内核状态；
2. gpu-metrics：三层渐进式采集显卡（显存/利用率/温度/功耗/进程）与系统 RAM/磁盘；
3. session-new / session-stop：创建与销毁 Colab 会话；
4. ls / upload / download：文件列表与传输；
5. exec / job-runner：同步执行与后台流式训练日志任务（含进度自动解析）。

全部结构化结果通过 stdout 单行 JSON 输出，异常亦返回可读 JSON。
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any
from urllib.parse import quote
import uuid

import requests
from google.auth.transport.requests import AuthorizedSession, Request
from google.oauth2.credentials import Credentials

from colab_cli.auth import (
    LEGACY_TOKEN_PATH,
    PUBLIC_SCOPES,
    _get_token_from_keyring,
    _save_token_to_keyring,
)
from colab_cli.client import (
    COLAB_CLIENT_AGENT_HEADER,
    Client,
    Prod,
    XSSI_PREFIX,
)
from colab_cli.commands.session import (
    assign_runtime,
    resolve_runtime_options,
)
from colab_cli.contents import ContentsClient
from colab_cli.history import HistoryLogger
from colab_cli.runtime import ColabRuntime
from colab_cli.state import SessionState, StateStore

COLAB_DOMAIN = "https://colab.research.google.com"
TOKENINFO_URL = "https://oauth2.googleapis.com/tokeninfo"

# 训练输出常见进度正则
_RE_PERCENT = re.compile(r"(?<!\d)(\d{1,3}(?:\.\d+)?)\s*%")
_RE_EPOCH = re.compile(r"(?i)\bepoch\s*[:=]?\s*(\d+)\s*/\s*(\d+)")
_RE_STEP = re.compile(r"(?i)\b(?:step|iter|it)\s*[:=]?\s*(\d+)\s*/\s*(\d+)")
_RE_FRAC = re.compile(r"\b(\d+)\s*/\s*(\d+)\b")
_RE_LOSS = re.compile(r"(?i)\b(?:loss|train_loss|val_loss)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)")

_SSH_PROBE_SCRIPT = (
    "if command -v nvidia-smi >/dev/null 2>&1; then "
    "echo '===GPU==='; "
    "nvidia-smi --query-gpu=index,name,utilization.gpu,utilization.memory,"
    "memory.used,memory.total,temperature.gpu,power.draw,power.limit,pstate "
    "--format=csv,noheader,nounits 2>/dev/null || true; "
    "echo '===APPS==='; "
    "nvidia-smi --query-compute-apps=pid,process_name,used_memory "
    "--format=csv,noheader,nounits 2>/dev/null || true; "
    "fi; "
    "echo '===MEM==='; free -b 2>/dev/null || true; "
    "echo '===DISK==='; df -B1 /content 2>/dev/null || df -B1 . 2>/dev/null || true"
)

_KERNEL_PROBE_PY = """
import json, os, shutil, subprocess

def _run(cmd):
    try:
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=6)
    except Exception:
        return ""

gpu_csv = _run([
    "nvidia-smi",
    "--query-gpu=index,name,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,power.limit,pstate",
    "--format=csv,noheader,nounits",
])
apps_csv = _run([
    "nvidia-smi",
    "--query-compute-apps=pid,process_name,used_memory",
    "--format=csv,noheader,nounits",
])
mem_total = None
mem_avail = None
try:
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("MemTotal:"):
                mem_total = int(line.split()[1]) * 1024
            elif line.startswith("MemAvailable:"):
                mem_avail = int(line.split()[1]) * 1024
except Exception:
    pass

disk_info = None
try:
    du = shutil.disk_usage("/content" if os.path.exists("/content") else ".")
    disk_info = {"totalBytes": du.total, "usedBytes": du.used, "freeBytes": du.free}
except Exception:
    pass

print("__COLAB_STUDIO_METRICS__=" + json.dumps({
    "gpuCsv": gpu_csv,
    "appsCsv": apps_csv,
    "ram": {
        "totalBytes": mem_total,
        "usedBytes": (mem_total - mem_avail) if (mem_total is not None and mem_avail is not None) else None,
        "freeBytes": mem_avail,
    } if mem_total is not None else None,
    "disk": disk_info,
}, ensure_ascii=False))
""".strip()


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _strip_xssi(text: str) -> str:
    if text.startswith(XSSI_PREFIX):
        return text[len(XSSI_PREFIX) :]
    if text.startswith(")]}'\r\n"):
        return text[6:]
    if text.startswith(")]}'"):
        return text[4:].lstrip("\r\n")
    return text


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in ("n/a", "[n/a]", "[not supported]", "none", "null", "unknown"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _safe_int(val: Any) -> int | None:
    f = _safe_float(val)
    return int(round(f)) if f is not None else None


def parse_nvidia_smi_csv(text: str) -> list[dict[str, Any]]:
    """解析 `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` 输出。"""
    gpus: list[dict[str, Any]] = []
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 6:
            continue
        mem_used = _safe_float(parts[4])
        mem_total = _safe_float(parts[5])
        vram_pct = (
            round(mem_used / mem_total * 100.0, 1)
            if (mem_used is not None and mem_total and mem_total > 0)
            else None
        )
        gpus.append(
            {
                "index": _safe_int(parts[0]) if _safe_int(parts[0]) is not None else len(gpus),
                "name": parts[1] or "Unknown GPU",
                "utilizationGpuPct": _safe_float(parts[2]),
                "utilizationMemPct": _safe_float(parts[3]),
                "memoryUsedMiB": mem_used,
                "memoryTotalMiB": mem_total,
                "memoryUsedPct": vram_pct,
                "temperatureC": _safe_float(parts[6]) if len(parts) > 6 else None,
                "powerDrawW": _safe_float(parts[7]) if len(parts) > 7 else None,
                "powerLimitW": _safe_float(parts[8]) if len(parts) > 8 else None,
                "pstate": (
                    parts[9]
                    if len(parts) > 9 and parts[9] and parts[9].lower() not in ("n/a", "[n/a]")
                    else None
                ),
            }
        )
    return gpus


def parse_compute_apps_csv(text: str) -> list[dict[str, Any]]:
    """解析 `nvidia-smi --query-compute-apps=pid,process_name,used_memory` 输出。"""
    apps: list[dict[str, Any]] = []
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        pid = _safe_int(parts[0])
        if pid is None:
            continue
        apps.append(
            {
                "pid": pid,
                "processName": parts[1] or "python",
                "usedMemoryMiB": _safe_float(parts[2]),
            }
        )
    return apps


def parse_colab_resources_json(data: dict[str, Any]) -> dict[str, Any]:
    """解析 Colab 运行时 `/api/resources` 返回的系统内存、磁盘与可选 GPU 指标。"""
    if not isinstance(data, dict):
        return {"gpus": [], "ram": None, "disk": None}

    ram = None
    mem_used = _safe_float(data.get("memoryUsageBytes"))
    mem_limit = _safe_float(data.get("memoryLimitBytes"))
    if mem_limit and mem_limit > 0:
        ram = {
            "usedBytes": int(mem_used) if mem_used is not None else None,
            "totalBytes": int(mem_limit),
            "usedPct": round((mem_used or 0.0) / mem_limit * 100.0, 1) if mem_used is not None else None,
        }

    disk = None
    disks = data.get("disks")
    if isinstance(disks, list) and disks:
        target = next((d for d in disks if isinstance(d, dict) and d.get("filesystem")), disks[0])
        if isinstance(target, dict):
            d_used = _safe_float(target.get("usedBytes"))
            d_avail = _safe_float(target.get("availableBytes"))
            d_total = _safe_float(target.get("totalBytes"))
            if d_total is None and d_used is not None and d_avail is not None:
                d_total = d_used + d_avail
            if d_total and d_total > 0:
                disk = {
                    "usedBytes": int(d_used) if d_used is not None else None,
                    "freeBytes": int(d_avail) if d_avail is not None else None,
                    "totalBytes": int(d_total),
                    "usedPct": round((d_used or 0.0) / d_total * 100.0, 1) if d_used is not None else None,
                }

    gpus: list[dict[str, Any]] = []
    raw_gpus = data.get("gpus")
    if isinstance(raw_gpus, list):
        for idx, g in enumerate(raw_gpus):
            if not isinstance(g, dict):
                continue
            g_used_bytes = _safe_float(g.get("memoryUsedBytes"))
            g_total_bytes = _safe_float(g.get("memoryTotalBytes"))
            g_used_mib = (
                round(g_used_bytes / (1024 * 1024), 1)
                if g_used_bytes is not None
                else _safe_float(g.get("memoryUsedMiB"))
            )
            g_total_mib = (
                round(g_total_bytes / (1024 * 1024), 1)
                if g_total_bytes is not None
                else _safe_float(g.get("memoryTotalMiB"))
            )
            vram_pct = (
                round(g_used_mib / g_total_mib * 100.0, 1)
                if (g_used_mib is not None and g_total_mib and g_total_mib > 0)
                else None
            )
            util_pct = _safe_float(g.get("utilizationPct"))
            if util_pct is None:
                util_raw = _safe_float(g.get("gpuUtilization"))
                if util_raw is not None:
                    util_pct = round(util_raw * 100.0, 1) if util_raw <= 1.0 else util_raw
            gpus.append(
                {
                    "index": idx,
                    "name": str(g.get("name") or g.get("model") or "GPU"),
                    "utilizationGpuPct": util_pct,
                    "utilizationMemPct": _safe_float(g.get("memoryUtilizationPct")),
                    "memoryUsedMiB": g_used_mib,
                    "memoryTotalMiB": g_total_mib,
                    "memoryUsedPct": vram_pct,
                    "temperatureC": _safe_float(g.get("temperatureC")),
                    "powerDrawW": _safe_float(g.get("powerDrawW")),
                    "powerLimitW": _safe_float(g.get("powerLimitW")),
                    "pstate": g.get("pstate"),
                }
            )

    return {"gpus": gpus, "ram": ram, "disk": disk}


def parse_free_and_df(mem_text: str, df_text: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """解析 `free -b` 与 `df -B1` 文本输出。"""
    ram = None
    for line in (mem_text or "").splitlines():
        if line.strip().lower().startswith("mem:"):
            parts = line.split()
            if len(parts) >= 3:
                total = _safe_int(parts[1])
                used = _safe_int(parts[2])
                avail = _safe_int(parts[6]) if len(parts) >= 7 else None
                if total and total > 0:
                    real_used = (total - avail) if avail is not None else used
                    ram = {
                        "totalBytes": total,
                        "usedBytes": real_used,
                        "usedPct": round((real_used or 0) / total * 100.0, 1) if real_used is not None else None,
                    }
            break

    disk = None
    df_lines = [ln.strip() for ln in (df_text or "").splitlines() if ln.strip()]
    if len(df_lines) >= 2:
        parts = df_lines[-1].split()
        if len(parts) >= 4:
            total = _safe_int(parts[1])
            used = _safe_int(parts[2])
            avail = _safe_int(parts[3])
            if total and total > 0:
                disk = {
                    "totalBytes": total,
                    "usedBytes": used,
                    "freeBytes": avail,
                    "usedPct": round((used or 0) / total * 100.0, 1) if used is not None else None,
                }
    return ram, disk


def parse_training_progress(line: str) -> dict[str, Any]:
    """从训练输出行中提取进度信息（Epoch、Step、百分比、Loss）。"""
    clean = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", line or "").strip()
    if not clean:
        return {}

    result: dict[str, Any] = {}
    ep = _RE_EPOCH.search(clean)
    if ep:
        cur, tot = int(ep.group(1)), int(ep.group(2))
        if tot > 0:
            result["epoch"] = f"{cur}/{tot}"
            result["progressPct"] = round(min(100.0, max(0.0, cur / tot * 100.0)), 1)

    st = _RE_STEP.search(clean)
    if st:
        cur, tot = int(st.group(1)), int(st.group(2))
        if tot > 0:
            result["step"] = f"{cur}/{tot}"
            if "progressPct" not in result:
                result["progressPct"] = round(min(100.0, max(0.0, cur / tot * 100.0)), 1)

    pct = _RE_PERCENT.search(clean)
    if pct:
        val = float(pct.group(1))
        if 0.0 <= val <= 100.0:
            result["progressPct"] = round(val, 1)
    elif "progressPct" not in result and "|" in clean:
        frac = _RE_FRAC.search(clean)
        if frac:
            cur, tot = int(frac.group(1)), int(frac.group(2))
            if 0 < tot <= 10_000_000 and cur <= tot:
                result["progressPct"] = round(cur / tot * 100.0, 1)

    loss = _RE_LOSS.search(clean)
    if loss:
        result["loss"] = float(loss.group(1))

    return result


def _load_credentials_non_interactive() -> tuple[Credentials | None, str | None, str | None]:
    creds: Credentials | None = None
    try:
        token_json = _get_token_from_keyring()
        if token_json:
            creds = Credentials.from_authorized_user_info(
                json.loads(token_json), PUBLIC_SCOPES
            )
    except Exception as exc:
        return None, "keyring_error", f"读取系统钥匙串 Colab 凭据失败：{exc}"

    if creds is None and os.path.exists(LEGACY_TOKEN_PATH):
        try:
            creds = Credentials.from_authorized_user_file(
                LEGACY_TOKEN_PATH, PUBLIC_SCOPES
            )
        except Exception as exc:
            return None, "token_invalid", f"读取本地旧版 Colab 凭据失败：{exc}"

    if creds is None:
        return (
            None,
            "not_authenticated",
            "尚未授权 Colab CLI，请先在系统终端执行 `colab usage` 完成授权。",
        )

    if not creds.valid:
        if creds.expired and creds.refresh_token:
            try:
                creds.refresh(Request())
                try:
                    _save_token_to_keyring(creds.to_json())
                except Exception:
                    pass
            except Exception as exc:
                return (
                    None,
                    "token_expired",
                    f"Colab 登录凭据已过期且静默刷新失败，请重新运行 `colab usage`：{exc}",
                )
        else:
            return (
                None,
                "token_expired",
                "Colab 登录凭据无效或缺少 refresh_token，请重新运行 `colab usage`。",
            )

    return creds, None, None


def _colab_get_json(creds: Credentials, path: str) -> dict[str, Any]:
    session = AuthorizedSession(creds)
    headers = {
        "Accept": "application/json",
        COLAB_CLIENT_AGENT_HEADER["key"]: COLAB_CLIENT_AGENT_HEADER["value"],
    }
    resp = session.request(
        "GET",
        f"{COLAB_DOMAIN}{path}",
        headers=headers,
        params={"authuser": "0"},
        timeout=10.0,
    )
    if resp.status_code in (401, 403):
        raise PermissionError(f"Colab 接口返回 HTTP {resp.status_code}，请重新执行 `colab usage` 授权。")
    if not resp.ok:
        raise RuntimeError(f"Colab 接口 {path} 返回 HTTP {resp.status_code}: {resp.reason}")
    body = _strip_xssi(resp.text)
    return json.loads(body) if body else {}


def _fetch_email(token: str | None) -> str:
    if not token:
        return ""
    try:
        resp = requests.get(TOKENINFO_URL, params={"access_token": token}, timeout=4.0)
        if resp.ok:
            return str(resp.json().get("email") or "")
    except Exception:
        pass
    return ""


def _normalize_accelerator(raw: Any) -> str:
    val = str(raw or "NONE").strip().upper()
    return "CPU" if val in ("", "NONE") else val


def _normalize_variant(raw: Any) -> str:
    if raw in (0, "0", "DEFAULT", None, ""):
        return "CPU"
    if raw in (1, "1", "GPU"):
        return "GPU"
    if raw in (2, "2", "TPU"):
        return "TPU"
    return str(raw)


def _normalize_shape(raw: Any) -> str:
    if raw in (1, "1", "HIGH_RAM", "High-RAM"):
        return "High-RAM"
    return "Standard"


def _query_kernel_status(runtime_url: str, token: str, kernel_id: str | None) -> dict[str, Any]:
    if not runtime_url or not token:
        return {}
    base = runtime_url.rstrip("/")
    headers = {
        "Accept": "application/json",
        COLAB_CLIENT_AGENT_HEADER["key"]: COLAB_CLIENT_AGENT_HEADER["value"],
        "X-Colab-Runtime-Proxy-Token": token,
    }
    try:
        resp = requests.get(
            f"{base}/api/kernels",
            headers=headers,
            params={"authuser": "0", "colab-runtime-proxy-token": token},
            timeout=4.0,
        )
        if not resp.ok:
            return {}
        kernels = resp.json()
        if not isinstance(kernels, list) or not kernels:
            return {}
        target = None
        if kernel_id:
            target = next((k for k in kernels if isinstance(k, dict) and k.get("id") == kernel_id), None)
        if target is None:
            target = kernels[0] if isinstance(kernels[0], dict) else None
        if not target:
            return {}
        return {
            "kernelId": target.get("id"),
            "executionState": str(target.get("execution_state") or "").lower() or None,
            "lastActivity": target.get("last_activity"),
            "connections": target.get("connections"),
        }
    except Exception:
        return {}


def _build_client(creds: Credentials) -> Client:
    session = AuthorizedSession(creds)
    return Client(Prod(), session)


def _sync_sessions(creds: Credentials) -> tuple[dict[str, SessionState], list[dict[str, Any]]]:
    store = StateStore()
    local_sessions = store.list()
    assign_info = _colab_get_json(creds, "/tun/m/assignments")
    raw_assignments = assign_info.get("assignments") or []

    # 自动清理远端已经销毁的本地僵尸条目
    remote_endpoints = {str(a.get("endpoint") or "") for a in raw_assignments}
    for lname, ls in list(local_sessions.items()):
        if ls.endpoint not in remote_endpoints:
            store.remove(lname)
            local_sessions.pop(lname, None)

    local_by_endpoint = {s.endpoint: s for s in local_sessions.values() if getattr(s, "endpoint", None)}
    merged: list[dict[str, Any]] = []

    for item in raw_assignments:
        endpoint = str(item.get("endpoint") or "")
        local_s = local_by_endpoint.get(endpoint)
        proxy_info = item.get("runtimeProxyInfo") or {}
        runtime_url = str(proxy_info.get("url") or (local_s.url if local_s else "") or "")
        token = str(proxy_info.get("token") or (local_s.token if local_s else "") or "")
        expires_sec = proxy_info.get("tokenExpiresInSeconds")

        # 刷新本地保存的 token 与 url，防止长时间运行时本地 token 过期
        if local_s and token and runtime_url:
            local_s.token = token
            local_s.url = runtime_url
            store.add(local_s)

        kinfo = _query_kernel_status(runtime_url, token, getattr(local_s, "kernel_id", None) if local_s else None)
        exec_state = kinfo.get("executionState")
        if local_s and getattr(local_s, "running", None):
            status = "BUSY"
        elif exec_state == "busy":
            status = "BUSY"
        elif exec_state in ("idle", "starting"):
            status = "IDLE" if exec_state == "idle" else "STARTING"
        else:
            status = "IDLE" if local_s else "REMOTE"

        last_exec = None
        if local_s and getattr(local_s, "last_execution", None):
            exec_file, exec_cell, exec_time = local_s.last_execution
            last_exec = {"file": exec_file, "cell": exec_cell, "time": exec_time}

        backend_path = f"/tun/m/{endpoint}"
        connect_url = (
            f"{COLAB_DOMAIN}/notebooks/empty.ipynb"
            f"?dbu={quote(backend_path, safe='')}"
            f"#datalabBackendUrl={COLAB_DOMAIN}{backend_path}"
        ) if endpoint else ""

        merged.append(
            {
                "endpoint": endpoint,
                "name": local_s.name if local_s else None,
                "managedByCli": local_s is not None,
                "accelerator": _normalize_accelerator(item.get("accelerator")),
                "variant": _normalize_variant(item.get("variant")),
                "machineShape": _normalize_shape(item.get("machineShape")),
                "status": status,
                "kernelState": exec_state,
                "lastActivity": kinfo.get("lastActivity"),
                "runningTask": getattr(local_s, "running", None) if local_s else None,
                "lastExecution": last_exec,
                "createdAt": local_s.created_at.isoformat() if (local_s and getattr(local_s, "created_at", None)) else None,
                "tokenExpiresInSeconds": int(expires_sec) if isinstance(expires_sec, (int, float)) else None,
                "runtimeUrl": runtime_url,
                "token": token,
                "url": connect_url,
            }
        )

    return local_sessions, merged


def cmd_preflight(include_email: bool = True) -> dict[str, Any]:
    creds, err_code, err_msg = _load_credentials_non_interactive()
    if creds is None:
        return {"ok": False, "code": err_code or "auth_error", "error": err_msg}

    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            fut_ccu = pool.submit(_colab_get_json, creds, "/tun/m/ccu-info")
            fut_sess = pool.submit(_sync_sessions, creds)
            fut_email = pool.submit(_fetch_email, creds.token) if include_email else None

            ccu_info = fut_ccu.result()
            _, assignments = fut_sess.result()
            email = fut_email.result() if fut_email is not None else ""
    except PermissionError as exc:
        return {"ok": False, "code": "auth_failed", "error": str(exc)}
    except requests.exceptions.Timeout:
        return {"ok": False, "code": "network_timeout", "error": "连接 Google Colab 超时。"}
    except Exception as exc:
        return {"ok": False, "code": "probe_error", "error": f"预检失败：{exc}"}

    # 剥离敏感 token 再向外输出
    public_assignments = []
    for a in assignments:
        item = dict(a)
        item.pop("token", None)
        item.pop("runtimeUrl", None)
        public_assignments.append(item)

    balance = float(ccu_info.get("currentBalance") or 0.0)
    rate = float(ccu_info.get("consumptionRateHourly") or 0.0)
    count = int(
        ccu_info.get("assignmentsCount")
        if ccu_info.get("assignmentsCount") is not None
        else len(public_assignments)
    )

    return {
        "ok": True,
        "email": email,
        "currentBalance": balance,
        "consumptionRateHourly": rate,
        "assignmentsCount": count,
        "eligibleGpus": [str(x) for x in (ccu_info.get("eligibleGpus") or [])],
        "ineligibleGpus": [str(x) for x in (ccu_info.get("ineligibleGpus") or [])],
        "eligibleTpus": [str(x) for x in (ccu_info.get("eligibleTpus") or [])],
        "assignments": public_assignments,
        "fetchedAt": _utc_now_iso(),
    }


def _resolve_target_session(
    creds: Credentials, session_name: str | None
) -> tuple[dict[str, Any] | None, SessionState | None, str | None]:
    local_sessions, assignments = _sync_sessions(creds)
    if not assignments:
        return None, None, "当前没有正在运行的 Colab 实例。"

    target = None
    if session_name:
        target = next(
            (a for a in assignments if a.get("name") == session_name or a.get("endpoint") == session_name),
            None,
        )
        if not target:
            return None, None, f"未找到名为 '{session_name}' 的活跃实例。"
    elif len(assignments) == 1:
        target = assignments[0]
    else:
        names = ", ".join(a.get("name") or a.get("endpoint") or "?" for a in assignments)
        return None, None, f"当前有多个活跃实例（{names}），请指定 sessionName。"

    local_s = None
    if target.get("name") and target["name"] in local_sessions:
        local_s = local_sessions[target["name"]]
    elif target.get("token") and target.get("runtimeUrl"):
        local_s = SessionState(
            name=target.get("name") or target["endpoint"],
            token=target["token"],
            url=target["runtimeUrl"],
            endpoint=target["endpoint"],
            variant=target.get("variant") or "DEFAULT",
            accelerator=target.get("accelerator") or "NONE",
            machine_shape=target.get("machineShape") or "STANDARD",
        )
    return target, local_s, None


def _has_supported_ssh_key() -> bool:
    ssh_dir = Path.home() / ".ssh"
    return any((ssh_dir / k).exists() for k in ("id_ed25519", "id_ed25519.pub", "id_ecdsa", "id_ecdsa.pub"))


def _probe_via_resources_api(runtime_url: str, token: str) -> dict[str, Any] | None:
    if not runtime_url or not token:
        return None
    base = runtime_url.rstrip("/")
    headers = {
        "Accept": "application/json",
        COLAB_CLIENT_AGENT_HEADER["key"]: COLAB_CLIENT_AGENT_HEADER["value"],
        "X-Colab-Runtime-Proxy-Token": token,
    }
    for path in ("/api/resources", "/api/metrics"):
        try:
            resp = requests.get(
                f"{base}{path}",
                headers=headers,
                params={"authuser": "0", "colab-runtime-proxy-token": token},
                timeout=4.0,
            )
            if resp.ok:
                data = resp.json()
                parsed = parse_colab_resources_json(data)
                if parsed.get("gpus") or parsed.get("ram") or parsed.get("disk"):
                    return parsed
        except Exception:
            continue
    return None


def _split_ssh_sections(output: str) -> dict[str, str]:
    sections: dict[str, list[str]] = {}
    current = ""
    for line in (output or "").splitlines():
        tag = line.strip()
        if tag in ("===GPU===", "===APPS===", "===MEM===", "===DISK==="):
            current = tag.strip("=")
            sections[current] = []
        elif current:
            sections[current].append(line)
    return {k: "\n".join(v) for k, v in sections.items()}


def _probe_via_ssh(session_name: str) -> dict[str, Any] | None:
    if not session_name or not _has_supported_ssh_key():
        return None
    colab_bin = shutil.which("colab") or str(Path.home() / ".local" / "bin" / "colab")
    if not os.path.exists(colab_bin):
        return None
    try:
        proc = subprocess.run(
            [colab_bin, "ssh", "-s", session_name, "--", _SSH_PROBE_SCRIPT],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=12,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        sec = _split_ssh_sections(proc.stdout)
        gpus = parse_nvidia_smi_csv(sec.get("GPU", ""))
        apps = parse_compute_apps_csv(sec.get("APPS", ""))
        ram, disk = parse_free_and_df(sec.get("MEM", ""), sec.get("DISK", ""))
        if not gpus and not ram and not disk:
            return None
        return {"gpus": gpus, "processes": apps, "ram": ram, "disk": disk}
    except Exception:
        return None


def _probe_via_kernel(local_s: SessionState) -> dict[str, Any] | None:
    runtime = ColabRuntime(
        local_s.url,
        local_s.token,
        session_name=local_s.name,
        kernel_id=local_s.kernel_id,
        session_id=local_s.session_id,
    )
    captured: list[str] = []

    def _hook(msg: dict[str, Any]) -> None:
        mtype = msg.get("msg_type")
        content = msg.get("content") or {}
        if mtype == "stream" and content.get("text"):
            captured.append(str(content["text"]))

    try:
        runtime.execute_code(_KERNEL_PROBE_PY, allow_stdin=False, output_hook=_hook, timeout=12.0)
    except Exception:
        return None
    finally:
        try:
            runtime.stop()
        except Exception:
            pass

    joined = "".join(captured)
    for line in joined.splitlines():
        if line.startswith("__COLAB_STUDIO_METRICS__="):
            raw_json = line.split("=", 1)[1]
            data = json.loads(raw_json)
            gpus = parse_nvidia_smi_csv(data.get("gpuCsv", ""))
            apps = parse_compute_apps_csv(data.get("appsCsv", ""))
            ram = data.get("ram")
            if ram and ram.get("totalBytes") and ram.get("usedBytes") is not None:
                ram["usedPct"] = round(ram["usedBytes"] / ram["totalBytes"] * 100.0, 1)
            disk = data.get("disk")
            if disk and disk.get("totalBytes") and disk.get("usedBytes") is not None:
                disk["usedPct"] = round(disk["usedBytes"] / disk["totalBytes"] * 100.0, 1)
            return {"gpus": gpus, "processes": apps, "ram": ram, "disk": disk}
    return None


def cmd_gpu_metrics(session_name: str | None = None, allow_kernel_fallback: bool = True) -> dict[str, Any]:
    creds, err_code, err_msg = _load_credentials_non_interactive()
    if creds is None:
        return {"ok": False, "code": err_code or "auth_error", "error": err_msg}

    try:
        target, local_s, err = _resolve_target_session(creds, session_name)
    except Exception as exc:
        return {"ok": False, "code": "session_lookup_error", "error": str(exc)}

    if err or not target:
        return {"ok": False, "code": "no_session", "error": err or "未找到活跃实例。"}

    is_gpu = target.get("variant") == "GPU" or target.get("accelerator") not in ("CPU", "NONE", "V5E1", "V6E1")
    source_chain: list[str] = []
    gpus: list[dict[str, Any]] = []
    processes: list[dict[str, Any]] = []
    ram = None
    disk = None

    # Tier 1: REST /api/resources（零内核干扰）
    rest_data = _probe_via_resources_api(target.get("runtimeUrl", ""), target.get("token", ""))
    if rest_data:
        source_chain.append("rest")
        gpus = rest_data.get("gpus") or []
        ram = rest_data.get("ram")
        disk = rest_data.get("disk")

    # Tier 2: SSH 并行采集完整 nvidia-smi（即使内核 BUSY 也能采）
    need_gpu_detail = is_gpu and (
        not gpus or all(g.get("temperatureC") is None and g.get("memoryUsedMiB") is None for g in gpus)
    )
    if (need_gpu_detail or (not ram and not disk)) and target.get("managedByCli") and target.get("name"):
        ssh_data = _probe_via_ssh(target["name"])
        if ssh_data:
            source_chain.append("ssh")
            if ssh_data.get("gpus"):
                gpus = ssh_data["gpus"]
            if ssh_data.get("processes"):
                processes = ssh_data["processes"]
            if ssh_data.get("ram"):
                ram = ssh_data["ram"]
            if ssh_data.get("disk"):
                disk = ssh_data["disk"]

    # Tier 3: 内核空闲时通过轻量化脚本兜底采集
    still_need_gpu = is_gpu and not gpus
    kernel_is_idle = target.get("status") != "BUSY" and target.get("kernelState") != "busy"
    if (still_need_gpu or (not ram and not disk)) and local_s and allow_kernel_fallback and kernel_is_idle:
        kernel_data = _probe_via_kernel(local_s)
        if kernel_data:
            source_chain.append("kernel")
            if kernel_data.get("gpus"):
                gpus = kernel_data["gpus"]
            if kernel_data.get("processes"):
                processes = kernel_data["processes"]
            if kernel_data.get("ram"):
                ram = kernel_data["ram"]
            if kernel_data.get("disk"):
                disk = kernel_data["disk"]

    note = None
    if is_gpu and not gpus:
        if not kernel_is_idle:
            note = "内核正在运行任务且未配置免密 SSH（~/.ssh/id_ed25519），待任务间歇或配好 SSH 密钥后可并发读取显存。"
        else:
            note = "未能从运行时读取到 nvidia-smi 显存明细（仅保留了基础资源信息）。"

    return {
        "ok": True,
        "sessionName": target.get("name") or target.get("endpoint"),
        "endpoint": target.get("endpoint"),
        "accelerator": target.get("accelerator"),
        "variant": target.get("variant"),
        "machineShape": target.get("machineShape"),
        "kernelStatus": target.get("status"),
        "hasGpu": bool(is_gpu),
        "source": "+".join(source_chain) if source_chain else "unavailable",
        "gpus": gpus,
        "processes": processes,
        "ram": ram,
        "disk": disk,
        "note": note,
        "collectedAt": _utc_now_iso(),
    }


def cmd_session_new(
    session_name: str | None = None,
    gpu: str | None = None,
    tpu: str | None = None,
    high_mem: bool = False,
) -> dict[str, Any]:
    creds, err_code, err_msg = _load_credentials_non_interactive()
    if creds is None:
        return {"ok": False, "code": err_code or "auth_error", "error": err_msg}

    name = (session_name or "").strip() or f"agy-{uuid.uuid4().hex[:6]}"
    store = StateStore()
    if store.get(name):
        return {"ok": False, "code": "session_exists", "error": f"本地已存在名为 '{name}' 的会话。"}

    try:
        variant, accelerator, shape = resolve_runtime_options(gpu=gpu, tpu=tpu, high_mem=high_mem)
        client = _build_client(creds)
        res = assign_runtime(client, variant=variant, accelerator=accelerator, shape=shape)
    except SystemExit as exc:
        return {"ok": False, "code": "assign_failed", "error": f"申请 Colab 实例失败（exit={exc.code}），请检查配额或显卡型号。"}
    except Exception as exc:
        return {"ok": False, "code": "assign_error", "error": f"申请 Colab 实例异常：{exc}"}

    token = res.runtime_proxy_info.token if hasattr(res, "runtime_proxy_info") else ""
    url = res.runtime_proxy_info.url if hasattr(res, "runtime_proxy_info") else ""
    endpoint = res.endpoint

    s = SessionState(
        name=name,
        token=token,
        url=url,
        endpoint=endpoint,
        token_expires_at=res.runtime_proxy_info.expires_at() if hasattr(res, "runtime_proxy_info") else None,
        variant=variant.value,
        accelerator=accelerator.value,
        machine_shape=shape.name,
    )
    store.add(s)
    HistoryLogger().log_event(
        name,
        "session_created",
        {"endpoint": endpoint, "variant": variant.value, "accelerator": accelerator.value, "machine_shape": s.machine_shape},
    )

    return {
        "ok": True,
        "session": {
            "name": name,
            "endpoint": endpoint,
            "accelerator": _normalize_accelerator(accelerator.value),
            "variant": _normalize_variant(variant.value),
            "machineShape": _normalize_shape(shape.name),
            "status": "IDLE",
        },
        "createdAt": _utc_now_iso(),
    }


def cmd_session_stop(session_name: str | None = None, stop_all: bool = False) -> dict[str, Any]:
    creds, err_code, err_msg = _load_credentials_non_interactive()
    if creds is None:
        return {"ok": False, "code": err_code or "auth_error", "error": err_msg}

    client = _build_client(creds)
    store = StateStore()
    history = HistoryLogger()
    _, assignments = _sync_sessions(creds)

    stopped: list[str] = []
    if stop_all:
        for a in assignments:
            ep = a["endpoint"]
            nm = a.get("name")
            if nm and store.get(nm):
                ls = store.get(nm)
                try:
                    ColabRuntime(ls.url, ls.token, kernel_id=ls.kernel_id).stop(shutdown_kernel=True)
                except Exception:
                    pass
                store.remove(nm)
            try:
                client.unassign(ep)
            except Exception:
                pass
            history.log_event(nm or ep, "session_terminated", {"reason": "colab_studio_stop_all"})
            stopped.append(nm or ep)
        return {"ok": True, "stopped": stopped}

    target, local_s, err = _resolve_target_session(creds, session_name)
    if err or not target:
        return {"ok": False, "code": "no_session", "error": err or "未找到目标会话。"}

    if local_s:
        try:
            ColabRuntime(local_s.url, local_s.token, kernel_id=local_s.kernel_id).stop(shutdown_kernel=True)
        except Exception:
            pass
    client.unassign(target["endpoint"])
    if target.get("name"):
        store.remove(target["name"])
    history.log_event(target.get("name") or target["endpoint"], "session_terminated", {"reason": "colab_studio_stop"})
    stopped.append(target.get("name") or target["endpoint"])
    return {"ok": True, "stopped": stopped}


def cmd_ls(session_name: str | None, remote_path: str) -> dict[str, Any]:
    creds, err_code, err_msg = _load_credentials_non_interactive()
    if creds is None:
        return {"ok": False, "code": err_code or "auth_error", "error": err_msg}
    _, local_s, err = _resolve_target_session(creds, session_name)
    if err or not local_s:
        return {"ok": False, "code": "no_session", "error": err or "未找到活跃会话。"}

    try:
        data = ContentsClient(local_s).list_dir(remote_path.lstrip("/") or "content")
        items = []
        if data.get("type") == "directory":
            for it in data.get("content", []):
                items.append(
                    {
                        "name": it.get("name"),
                        "path": it.get("path"),
                        "type": it.get("type"),
                        "size": it.get("size"),
                        "lastModified": it.get("last_modified"),
                    }
                )
        else:
            items.append(
                {
                    "name": data.get("name"),
                    "path": data.get("path"),
                    "type": data.get("type"),
                    "size": data.get("size"),
                    "lastModified": data.get("last_modified"),
                }
            )
        return {"ok": True, "path": remote_path, "items": items}
    except Exception as exc:
        return {"ok": False, "code": "ls_failed", "error": f"读取远端目录失败：{exc}"}


def cmd_upload(session_name: str | None, local_path: str, remote_path: str) -> dict[str, Any]:
    if not os.path.isfile(local_path):
        return {"ok": False, "code": "local_not_found", "error": f"本地文件不存在：{local_path}"}
    creds, err_code, err_msg = _load_credentials_non_interactive()
    if creds is None:
        return {"ok": False, "code": err_code or "auth_error", "error": err_msg}
    target, local_s, err = _resolve_target_session(creds, session_name)
    if err or not local_s or not target:
        return {"ok": False, "code": "no_session", "error": err or "未找到活跃会话。"}

    size_bytes = os.path.getsize(local_path)
    t0 = time.monotonic()
    try:
        clean_remote = remote_path.lstrip("/")
        ContentsClient(local_s).upload(local_path, clean_remote)
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        HistoryLogger().log_event(
            target.get("name") or target["endpoint"],
            "file_operation",
            {"op": "upload", "local": local_path, "remote": clean_remote, "bytes": size_bytes},
        )
        return {
            "ok": True,
            "sessionName": target.get("name") or target["endpoint"],
            "localPath": local_path,
            "remotePath": "/" + clean_remote,
            "sizeBytes": size_bytes,
            "elapsedMs": elapsed_ms,
        }
    except Exception as exc:
        return {"ok": False, "code": "upload_failed", "error": f"上传文件失败：{exc}"}


def cmd_download(session_name: str | None, remote_path: str, local_path: str) -> dict[str, Any]:
    creds, err_code, err_msg = _load_credentials_non_interactive()
    if creds is None:
        return {"ok": False, "code": err_code or "auth_error", "error": err_msg}
    target, local_s, err = _resolve_target_session(creds, session_name)
    if err or not local_s or not target:
        return {"ok": False, "code": "no_session", "error": err or "未找到活跃会话。"}

    t0 = time.monotonic()
    try:
        parent = Path(local_path).expanduser().resolve().parent
        parent.mkdir(parents=True, exist_ok=True)
        resolved_local = str(Path(local_path).expanduser().resolve())
        clean_remote = remote_path.lstrip("/")
        ContentsClient(local_s).download(clean_remote, resolved_local)
        size_bytes = os.path.getsize(resolved_local) if os.path.exists(resolved_local) else 0
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        HistoryLogger().log_event(
            target.get("name") or target["endpoint"],
            "file_operation",
            {"op": "download", "remote": clean_remote, "local": resolved_local, "bytes": size_bytes},
        )
        return {
            "ok": True,
            "sessionName": target.get("name") or target["endpoint"],
            "remotePath": "/" + clean_remote,
            "localPath": resolved_local,
            "sizeBytes": size_bytes,
            "elapsedMs": elapsed_ms,
        }
    except Exception as exc:
        return {"ok": False, "code": "download_failed", "error": f"下载文件失败：{exc}"}


def _run_code_on_session(
    local_s: SessionState,
    code: str,
    timeout_sec: float | None = None,
    log_path: str | None = None,
    meta_path: str | None = None,
) -> dict[str, Any]:
    store = StateStore()
    history = HistoryLogger()
    log_fp = open(log_path, "a", encoding="utf-8", buffering=1) if log_path else None
    lines_buf: list[str] = []
    err_lines: list[str] = []
    latest_progress: dict[str, Any] = {}
    last_meta_flush = 0.0

    def _flush_meta(status: str, exit_code: int | None = None, error_msg: str | None = None) -> None:
        if not meta_path:
            return
        payload = {
            "status": status,
            "updatedAt": _utc_now_iso(),
            "exitCode": exit_code,
            "error": error_msg,
            **latest_progress,
        }
        tmp = f"{meta_path}.tmp"
        with open(tmp, "w", encoding="utf-8") as mf:
            json.dump(payload, mf, ensure_ascii=False)
        os.replace(tmp, meta_path)

    def _on_started(kid: str) -> None:
        local_s.kernel_id = kid
        store.add(local_s)

    def _on_sess_started(sid: str) -> None:
        local_s.session_id = sid
        store.add(local_s)

    def _handle_chunk(text: str, is_err: bool = False) -> None:
        nonlocal last_meta_flush
        if log_fp:
            log_fp.write(text)
        target_buf = err_lines if is_err else lines_buf
        target_buf.append(text)
        for ln in text.splitlines():
            prog = parse_training_progress(ln)
            if prog:
                latest_progress.update(prog)
        now = time.monotonic()
        if meta_path and (now - last_meta_flush >= 1.0 or latest_progress):
            last_meta_flush = now
            _flush_meta("running")

    def _output_hook(msg: dict[str, Any]) -> None:
        mtype = msg.get("msg_type")
        content = msg.get("content") or {}
        if mtype == "stream":
            txt = str(content.get("text") or "")
            _handle_chunk(txt, is_err=(content.get("name") == "stderr"))
        elif mtype == "error":
            tb = "\n".join(content.get("traceback") or [])
            msg_txt = tb or f"{content.get('ename', 'Error')}: {content.get('evalue', '')}"
            _handle_chunk(msg_txt + "\n", is_err=True)
        elif mtype in ("execute_result", "display_data"):
            data = content.get("data") or {}
            if isinstance(data, dict) and data.get("text/plain"):
                _handle_chunk(str(data["text/plain"]) + "\n", is_err=False)

    runtime = ColabRuntime(
        local_s.url,
        local_s.token,
        session_name=local_s.name,
        history=history,
        kernel_id=local_s.kernel_id,
        session_id=local_s.session_id,
        on_kernel_started=_on_started,
        on_session_started=_on_sess_started,
    )

    t0 = time.monotonic()
    exit_code = 0
    error_msg = None
    _flush_meta("running")
    try:
        local_s.running = "colab_studio"
        store.add(local_s)
        runtime.execute_code(
            code,
            allow_stdin=False,
            output_hook=_output_hook,
            timeout=timeout_sec if (timeout_sec and timeout_sec > 0) else None,
        )
    except SystemExit as exc:
        code_val = exc.code
        exit_code = int(code_val) if isinstance(code_val, int) else 1
        if exit_code != 0:
            error_msg = f"脚本以状态码 {exit_code} 退出"
    except Exception as exc:
        exit_code = 1
        error_msg = str(exc)
        _handle_chunk(f"[colab_studio] 执行异常: {exc}\n", is_err=True)
    finally:
        local_s.running = None
        local_s.last_execution = ("colab_studio", None, _utc_now_iso())
        store.add(local_s)
        try:
            runtime.stop()
        except Exception:
            pass
        if log_fp:
            log_fp.close()

    elapsed_ms = int((time.monotonic() - t0) * 1000)
    final_status = "completed" if exit_code == 0 else "failed"
    _flush_meta(final_status, exit_code=exit_code, error_msg=error_msg)

    stdout_text = "".join(lines_buf)
    stderr_text = "".join(err_lines)
    if len(stdout_text) > 12000:
        stdout_text = "...[前面日志已省略]\n" + stdout_text[-12000:]
    if len(stderr_text) > 6000:
        stderr_text = "...[前面错误输出已省略]\n" + stderr_text[-6000:]

    return {
        "ok": exit_code == 0,
        "exitCode": exit_code,
        "elapsedMs": elapsed_ms,
        "stdout": stdout_text,
        "stderr": stderr_text,
        "error": error_msg,
        **latest_progress,
    }


def cmd_exec(
    session_name: str | None,
    code: str | None,
    file_path: str | None,
    timeout_sec: float | None,
) -> dict[str, Any]:
    if file_path:
        if not os.path.isfile(file_path):
            return {"ok": False, "code": "file_not_found", "error": f"脚本文件不存在：{file_path}"}
        with open(file_path, "r", encoding="utf-8") as f:
            script_code = f.read()
    elif code is not None:
        script_code = code
    else:
        return {"ok": False, "code": "missing_code", "error": "必须提供 code 或 filePath。"}

    creds, err_code, err_msg = _load_credentials_non_interactive()
    if creds is None:
        return {"ok": False, "code": err_code or "auth_error", "error": err_msg}
    target, local_s, err = _resolve_target_session(creds, session_name)
    if err or not local_s or not target:
        return {"ok": False, "code": "no_session", "error": err or "未找到活跃会话。"}

    res = _run_code_on_session(local_s, script_code, timeout_sec=timeout_sec)
    res["sessionName"] = target.get("name") or target["endpoint"]
    return res


def cmd_job_runner(
    session_name: str | None,
    code: str | None,
    file_path: str | None,
    log_path: str,
    meta_path: str,
    timeout_sec: float | None,
) -> dict[str, Any]:
    if file_path:
        with open(file_path, "r", encoding="utf-8") as f:
            script_code = f.read()
    else:
        script_code = code or ""

    creds, err_code, err_msg = _load_credentials_non_interactive()
    if creds is None:
        Path(meta_path).write_text(
            json.dumps({"status": "failed", "error": err_msg, "updatedAt": _utc_now_iso()}, ensure_ascii=False),
            encoding="utf-8",
        )
        return {"ok": False, "code": err_code, "error": err_msg}

    target, local_s, err = _resolve_target_session(creds, session_name)
    if err or not local_s or not target:
        Path(meta_path).write_text(
            json.dumps({"status": "failed", "error": err or "未找到活跃会话", "updatedAt": _utc_now_iso()}, ensure_ascii=False),
            encoding="utf-8",
        )
        return {"ok": False, "code": "no_session", "error": err}

    return _run_code_on_session(
        local_s,
        script_code,
        timeout_sec=timeout_sec,
        log_path=log_path,
        meta_path=meta_path,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Colab Studio Python Worker")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("preflight")
    p_pre.add_argument("--no-email", action="store_true")

    p_gpu = sub.add_parser("gpu-metrics")
    p_gpu.add_argument("--session", default=None)
    p_gpu.add_argument("--no-kernel-fallback", action="store_true")

    p_new = sub.add_parser("session-new")
    p_new.add_argument("--session", default=None)
    p_new.add_argument("--gpu", default=None)
    p_new.add_argument("--tpu", default=None)
    p_new.add_argument("--high-mem", action="store_true")

    p_stop = sub.add_parser("session-stop")
    p_stop.add_argument("--session", default=None)
    p_stop.add_argument("--all", action="store_true")

    p_ls = sub.add_parser("ls")
    p_ls.add_argument("--session", default=None)
    p_ls.add_argument("--path", default="/content")

    p_up = sub.add_parser("upload")
    p_up.add_argument("--session", default=None)
    p_up.add_argument("--local", required=True)
    p_up.add_argument("--remote", required=True)

    p_dl = sub.add_parser("download")
    p_dl.add_argument("--session", default=None)
    p_dl.add_argument("--remote", required=True)
    p_dl.add_argument("--local", required=True)

    p_ex = sub.add_parser("exec")
    p_ex.add_argument("--session", default=None)
    p_ex.add_argument("--code", default=None)
    p_ex.add_argument("--file", default=None)
    p_ex.add_argument("--timeout", type=float, default=None)

    p_job = sub.add_parser("job-runner")
    p_job.add_argument("--session", default=None)
    p_job.add_argument("--code", default=None)
    p_job.add_argument("--file", default=None)
    p_job.add_argument("--log-path", required=True)
    p_job.add_argument("--meta-path", required=True)
    p_job.add_argument("--timeout", type=float, default=None)

    args = parser.parse_args()
    if args.cmd == "preflight":
        out = cmd_preflight(include_email=not args.no_email)
    elif args.cmd == "gpu-metrics":
        out = cmd_gpu_metrics(session_name=args.session, allow_kernel_fallback=not args.no_kernel_fallback)
    elif args.cmd == "session-new":
        out = cmd_session_new(session_name=args.session, gpu=args.gpu, tpu=args.tpu, high_mem=args.high_mem)
    elif args.cmd == "session-stop":
        out = cmd_session_stop(session_name=args.session, stop_all=args.all)
    elif args.cmd == "ls":
        out = cmd_ls(session_name=args.session, remote_path=args.path)
    elif args.cmd == "upload":
        out = cmd_upload(session_name=args.session, local_path=args.local, remote_path=args.remote)
    elif args.cmd == "download":
        out = cmd_download(session_name=args.session, remote_path=args.remote, local_path=args.local)
    elif args.cmd == "exec":
        out = cmd_exec(session_name=args.session, code=args.code, file_path=args.file, timeout_sec=args.timeout)
    elif args.cmd == "job-runner":
        out = cmd_job_runner(
            session_name=args.session,
            code=args.code,
            file_path=args.file,
            log_path=args.log_path,
            meta_path=args.meta_path,
            timeout_sec=args.timeout,
        )
    else:
        out = {"ok": False, "error": f"Unknown command: {args.cmd}"}

    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
