import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid

import numpy as np
import torch

import folder_paths
from aiohttp import web
from server import PromptServer
try:
    from comfy_api.latest import InputImpl
except Exception:
    InputImpl = None

MAX_VIDEOS = 20
VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".flv", ".wmv")


# ---------------------------------------------------------------------------
#  FFmpeg
# ---------------------------------------------------------------------------

def _find_exe(name):
    p = shutil.which(name)
    if p:
        return p
    for base in [folder_paths.base_path, os.path.dirname(folder_paths.base_path)]:
        for ext in ("", ".exe"):
            c = os.path.join(base, name + ext)
            if os.path.isfile(c):
                return c
    return name


def _ffmpeg():
    return _find_exe("ffmpeg")


def _ffprobe():
    return _find_exe("ffprobe")


def _probe(path):
    try:
        r = subprocess.run(
            [_ffprobe(), "-v", "quiet", "-print_format", "json",
             "-show_format", "-show_streams", path],
            capture_output=True, text=True, timeout=30,
        )
        if r.returncode != 0:
            return None
        d = json.loads(r.stdout)
        dur = float(d.get("format", {}).get("duration", 0))
        vs = next((s for s in d.get("streams", []) if s.get("codec_type") == "video"), None)
        if not vs:
            return None
        w, h = int(vs.get("width", 0)), int(vs.get("height", 0))
        fps_s = vs.get("r_frame_rate", "30/1")
        if "/" in fps_s:
            n, dn = fps_s.split("/")
            fps = float(n) / float(dn) if float(dn) else 30.0
        else:
            fps = float(fps_s)
        return {"duration": round(dur, 3), "width": w, "height": h,
                "fps": round(fps, 2), "codec": vs.get("codec_name", "")}
    except Exception:
        return None


def _load_video_frames(video_path):
    """Decode a video file into a float32 tensor [N, H, W, 3] in [0,1]."""
    info = _probe(video_path)
    if not info or info["width"] == 0 or info["height"] == 0:
        return torch.zeros(1, 64, 64, 3, dtype=torch.float32)

    w, h = info["width"], info["height"]
    frame_bytes = w * h * 3

    cmd = [
        _ffmpeg(), "-i", video_path,
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-v", "quiet", "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    frames = []
    try:
        while True:
            raw = proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            frames.append(
                np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
            )
    finally:
        proc.stdout.close()
        proc.wait()

    if not frames:
        return torch.zeros(1, h, w, 3, dtype=torch.float32)

    print(f"[VideoMerger] Decoded {len(frames)} frames ({w}×{h})")
    arr = np.stack(frames).astype(np.float32) / 255.0
    return torch.from_numpy(arr)


def _thumb_bytes(path, ts=0.5, w=160):
    try:
        r = subprocess.run(
            [_ffmpeg(), "-y", "-ss", str(ts), "-i", path,
             "-vframes", "1", "-vf", f"scale={w}:-1",
             "-f", "image2pipe", "-vcodec", "mjpeg", "-"],
            capture_output=True, timeout=15,
        )
        if r.returncode == 0 and r.stdout:
            return r.stdout
    except Exception:
        pass
    return None


# ---------------------------------------------------------------------------
#  Path helpers
# ---------------------------------------------------------------------------

def _resolve(raw):
    c = (raw or "").strip().strip('"').strip("'").replace("\\", "/").strip("/")
    if not c:
        return ""

    # Handle Comfy annotated filepath format when available.
    try:
        if hasattr(folder_paths, "get_annotated_filepath"):
            ann = folder_paths.get_annotated_filepath(c)
            if ann and os.path.isfile(ann):
                return os.path.abspath(ann)
    except Exception:
        pass

    inp = os.path.abspath(folder_paths.get_input_directory())
    iname = os.path.basename(inp).lower()
    if c.lower().startswith(f"{iname}/"):
        c = c[len(iname) + 1:]
    path = os.path.abspath(c) if os.path.isabs(c) else os.path.abspath(os.path.join(inp, c))
    if not os.path.exists(path):
        fb = os.path.join(inp, os.path.basename(c))
        if os.path.exists(fb):
            path = os.path.abspath(fb)
    return path


def _looks_like_video_path(s):
    ss = str(s or "").strip().lower()
    return ss.endswith(VIDEO_EXTS)


def _safe_preview(value, limit=160):
    try:
        s = repr(value)
    except Exception:
        s = str(type(value))
    s = s.replace("\n", " ")
    return s[:limit]


def _walk_values(value, seen=None, depth=0, max_depth=5):
    """Yield nested values from dict/list/tuple/object recursively."""
    if seen is None:
        seen = set()
    if depth > max_depth:
        return
    obj_id = id(value)
    if obj_id in seen:
        return
    seen.add(obj_id)

    yield value

    if isinstance(value, dict):
        for v in value.values():
            yield from _walk_values(v, seen, depth + 1, max_depth)
        return

    if isinstance(value, (list, tuple, set)):
        for v in value:
            yield from _walk_values(v, seen, depth + 1, max_depth)
        return

    # For custom classes, inspect __dict__ / dataclass-like attributes.
    if hasattr(value, "__dict__"):
        try:
            for v in vars(value).values():
                yield from _walk_values(v, seen, depth + 1, max_depth)
        except Exception:
            pass


def _extract_path(value):
    """Extract a file-path string from any node output type."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        for k in ("path", "video_path", "video", "filename",
                   "file", "filepath", "file_path", "name"):
            v = value.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
        for v in value.values():
            if isinstance(v, str) and 1 < len(v.strip()) < 1024:
                return v.strip()
    if isinstance(value, (list, tuple)) and value:
        return _extract_path(value[0])
    s = str(value).strip()
    if 1 < len(s) < 1024 and not s.startswith(("<", "tensor", "Tensor")):
        return s
    return ""


def _to_number(v, default=30.0):
    try:
        return float(v)
    except Exception:
        return float(default)


def _dict_media_to_path(d):
    """Resolve Comfy media dict like {filename, subfolder, type} to absolute path."""
    filename = str(d.get("filename", "")).strip()
    if not filename:
        return ""
    subfolder = str(d.get("subfolder", "")).strip().strip("/\\")
    mtype = str(d.get("type", "input")).strip().lower()

    if mtype == "output":
        base = folder_paths.get_output_directory()
    elif mtype == "temp":
        base = folder_paths.get_temp_directory() if hasattr(folder_paths, "get_temp_directory") else folder_paths.get_input_directory()
    else:
        base = folder_paths.get_input_directory()

    if subfolder:
        return os.path.abspath(os.path.join(base, subfolder, filename))
    return os.path.abspath(os.path.join(base, filename))


def _frames_to_video_file(frames, fps, out_path):
    """
    Encode frames tensor/array [N,H,W,3] to mp4 using ffmpeg.
    Accepts float [0,1] or uint8.
    """
    if isinstance(frames, torch.Tensor):
        arr = frames.detach().cpu().numpy()
    else:
        arr = np.asarray(frames)

    if arr.ndim != 4:
        raise ValueError("frames tensor shape must be [N,H,W,C]")
    if arr.shape[-1] != 3:
        raise ValueError("frames tensor last dim must be 3 (RGB)")

    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0.0, 1.0)
        arr = (arr * 255.0).astype(np.uint8)

    n, h, w, _ = arr.shape
    if n <= 0:
        raise ValueError("frames tensor is empty")

    cmd = [
        _ffmpeg(), "-y",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}",
        "-r", str(max(1.0, _to_number(fps, 30.0))),
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        out_path,
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for i in range(n):
            p.stdin.write(arr[i].tobytes())
        p.stdin.close()
        stderr = p.stderr.read().decode("utf-8", errors="ignore")
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"encode frames failed: {stderr[-500:]}")
    finally:
        try:
            p.stdin.close()
        except Exception:
            pass
        try:
            p.stderr.close()
        except Exception:
            pass
    return out_path


def _video_obj_to_file(video_obj, slot_idx, work_dir):
    """
    Materialize a Comfy Video object to a local mp4 file.
    Supports objects exposing either `save_to` or `get_components`.
    """
    out = os.path.join(work_dir, f"slot_{slot_idx:02d}_videoobj.mp4")

    # Prefer save_to if available.
    if hasattr(video_obj, "save_to") and callable(getattr(video_obj, "save_to")):
        try:
            video_obj.save_to(out)
            if os.path.isfile(out):
                return out
        except Exception:
            pass

    # Fallback to components -> frames encode.
    if hasattr(video_obj, "get_components") and callable(getattr(video_obj, "get_components")):
        comps = video_obj.get_components()
        frames = getattr(comps, "images", None)
        fps = getattr(comps, "frame_rate", 30.0)
        return _frames_to_video_file(frames, _to_number(fps, 30.0), out)

    raise ValueError("unsupported video object type")


def _resolve_video_input(raw, slot_idx, work_dir):
    """
    Resolve arbitrary connected value to a local video file path.
    Supports:
    - path strings
    - dict/object with filename/subfolder/type
    - dict/object with path/video_path/filepath
    - tensor/array frames [N,H,W,3] (auto-encodes temp mp4)
    """
    # -1) Native Comfy Video object (e.g. from LoadVideo node)
    if hasattr(raw, "get_dimensions") and (
        hasattr(raw, "save_to") or hasattr(raw, "get_components")
    ):
        try:
            p = _video_obj_to_file(raw, slot_idx, work_dir)
            if p and os.path.isfile(p):
                return p
        except Exception:
            pass

    # 0) Tuple/list composite outputs (very common in video loader nodes)
    if isinstance(raw, (list, tuple)):
        # Try direct path/object resolution from each item first.
        for item in raw:
            if isinstance(item, str):
                p = _resolve(item)
                if p and os.path.isfile(p):
                    return p
            if isinstance(item, dict):
                # media dict
                if "filename" in item:
                    p = _dict_media_to_path(item)
                    if p and os.path.isfile(p):
                        return p
                # path-like keys
                for k in ("path", "video_path", "filepath", "file", "name"):
                    v = item.get(k)
                    if isinstance(v, str) and v.strip():
                        p = _resolve(v.strip())
                        if p and os.path.isfile(p):
                            return p

        # If tuple/list contains frame tensors, encode first one to temp video.
        tensor_item = None
        fps_hint = 30.0
        for item in raw:
            if isinstance(item, torch.Tensor) or isinstance(item, np.ndarray):
                tensor_item = item
            elif isinstance(item, (int, float)):
                # common pattern: (frames, fps, ...)
                if 1 <= float(item) <= 240:
                    fps_hint = float(item)
            elif isinstance(item, dict):
                if "fps" in item:
                    try:
                        fps_hint = float(item.get("fps", fps_hint))
                    except Exception:
                        pass

        if tensor_item is not None:
            out = os.path.join(work_dir, f"slot_{slot_idx:02d}_tuple_frames.mp4")
            return _frames_to_video_file(tensor_item, fps_hint, out)

        # Final recursive attempt for nested structures.
        for item in raw:
            p = _resolve_video_input(item, slot_idx, work_dir)
            if p and os.path.isfile(p):
                return p

    # 1) Plain path extraction
    ps = _extract_path(raw)
    if ps:
        path = _resolve(ps)
        if path and os.path.isfile(path):
            return path

    # 2) Dict-like media metadata
    if isinstance(raw, dict):
        if "filename" in raw:
            p = _dict_media_to_path(raw)
            if p and os.path.isfile(p):
                return p
        # Nested media dicts
        for k in ("video", "media", "value", "data"):
            v = raw.get(k)
            if isinstance(v, dict) and "filename" in v:
                p = _dict_media_to_path(v)
                if p and os.path.isfile(p):
                    return p
        # Frames dict
        frames = raw.get("images") or raw.get("frames")
        if isinstance(frames, torch.Tensor) or isinstance(frames, np.ndarray):
            fps = raw.get("fps", raw.get("frame_rate", 30.0))
            out = os.path.join(work_dir, f"slot_{slot_idx:02d}_tensor.mp4")
            return _frames_to_video_file(frames, fps, out)

    # 3) Object attrs
    for attr_name in ("filename", "path", "video_path", "filepath"):
        if hasattr(raw, attr_name):
            v = getattr(raw, attr_name)
            if isinstance(v, str) and v.strip():
                p = _resolve(v.strip())
                if p and os.path.isfile(p):
                    return p

    # 4) Raw tensor frames
    if isinstance(raw, torch.Tensor) or isinstance(raw, np.ndarray):
        out = os.path.join(work_dir, f"slot_{slot_idx:02d}_frames.mp4")
        return _frames_to_video_file(raw, 30.0, out)

    # 5) Deep recursive extraction for unknown custom objects.
    #    We scan nested fields for:
    #    - existing absolute/relative video file paths
    #    - frame tensors/arrays
    found_tensor = None
    found_fps = 30.0
    for item in _walk_values(raw):
        # path-like strings
        if isinstance(item, str):
            txt = item.strip()
            if not txt:
                continue
            if _looks_like_video_path(txt):
                p = _resolve(txt)
                if p and os.path.isfile(p):
                    return p
            # Sometimes object holds path-like string without extension check
            p = _resolve(txt)
            if p and os.path.isfile(p):
                return p
            continue

        # nested media dict encoded as object string fields are handled above
        if isinstance(item, (int, float)):
            v = float(item)
            if 1.0 <= v <= 240.0:
                found_fps = v
            continue

        if isinstance(item, torch.Tensor) or isinstance(item, np.ndarray):
            # choose first valid [N,H,W,3] tensor
            try:
                shape = tuple(item.shape)
            except Exception:
                shape = ()
            if len(shape) == 4 and shape[-1] == 3:
                found_tensor = item
                break

    if found_tensor is not None:
        out = os.path.join(work_dir, f"slot_{slot_idx:02d}_deep_frames.mp4")
        return _frames_to_video_file(found_tensor, found_fps, out)

    # 6) Final fallback: string repr path heuristic
    s = str(raw).strip()
    if s and len(s) < 2048:
        p = _resolve(s)
        if p and os.path.isfile(p):
            return p
    return ""


# ---------------------------------------------------------------------------
#  Node
# ---------------------------------------------------------------------------

class RH_VideoMergerUI:
    """Connect multiple video loaders, trim each clip, merge into one."""

    @classmethod
    def INPUT_TYPES(cls):
        opt = {}
        for i in range(1, MAX_VIDEOS + 1):
            opt[f"video_{i}"] = ("*", {"forceInput": True})
            opt[f"video_{i}_start"] = ("FLOAT", {
                "default": 0.0, "min": 0.0, "max": 86400.0, "step": 0.1,
                "display": "number",
            })
            opt[f"video_{i}_end"] = ("FLOAT", {
                "default": 0.0, "min": 0.0, "max": 86400.0, "step": 0.1,
                "display": "number",
            })
        return {
            "required": {
                "output_format": (["mp4", "mov", "mkv"], {"default": "mp4"}),
            },
            "optional": opt,
        }

    RETURN_TYPES = ("*",)
    RETURN_NAMES = ("video",)
    OUTPUT_NODE = True
    FUNCTION = "merge_videos"
    CATEGORY = "CP/Video"
    DESCRIPTION = "连接多个视频，裁剪后合并。仅输出 video（可直接连保存视频节点）。"

    def merge_videos(self, output_format="mp4", **kw):
        ffmpeg = _ffmpeg()
        out_dir = folder_paths.get_output_directory()
        tmp = tempfile.mkdtemp(prefix="cp_vmerge_")

        clips = []
        for i in range(1, MAX_VIDEOS + 1):
            raw = kw.get(f"video_{i}")
            if raw is None:
                continue
            try:
                path = _resolve_video_input(raw, i, tmp)
            except Exception as e:
                print(f"[VideoMerger] video_{i} resolve error: {e}")
                path = ""
            if not path or not os.path.isfile(path):
                print(
                    f"[VideoMerger] video_{i} unresolved "
                    f"type={type(raw).__name__} preview={_safe_preview(raw)}"
                )
                continue
            clips.append({
                "path": path,
                "start": max(0.0, float(kw.get(f"video_{i}_start", 0))),
                "end": max(0.0, float(kw.get(f"video_{i}_end", 0))),
            })

        if not clips:
            raise ValueError("未连接任何有效视频，请至少连接一个视频加载节点。")

        try:
            info0 = _probe(clips[0]["path"])
            ow = info0["width"] if info0 else 1920
            oh = info0["height"] if info0 else 1080
            ofps = info0["fps"] if info0 else 30
            ow, oh = max(2, (ow // 2) * 2), max(2, (oh // 2) * 2)

            trimmed = []
            for idx, c in enumerate(clips):
                t = os.path.join(tmp, f"c{idx:03d}.mp4")
                cmd = [ffmpeg, "-y"]
                # When end is 0, default to full video duration (matches UI expectation).
                if c["end"] <= 0:
                    info = _probe(c["path"])
                    if info and info.get("duration", 0) > 0:
                        c["end"] = float(info["duration"])
                if c["start"] > 0:
                    cmd += ["-ss", str(c["start"])]
                cmd += ["-i", c["path"]]
                if c["end"] > 0 and c["end"] > c["start"]:
                    cmd += ["-t", str(c["end"] - c["start"])]

                cmd += [
                    "-vf",
                    f"scale={ow}:{oh}:force_original_aspect_ratio=decrease,"
                    f"pad={ow}:{oh}:(ow-iw)/2:(oh-ih)/2:color=black,"
                    f"fps={ofps}",
                    "-c:v", "libx264", "-preset", "fast", "-crf", "18",
                    "-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", t,
                ]
                name = os.path.basename(c["path"])
                print(f"[VideoMerger] {idx + 1}/{len(clips)}: {name}")
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
                if p.returncode != 0:
                    print(f"[VideoMerger] Error: {(p.stderr or '')[-600:]}")
                    raise RuntimeError(f"FFmpeg 处理失败: {name}")
                trimmed.append(t)

            if not trimmed:
                raise ValueError("没有片段处理成功。")

            cat = os.path.join(tmp, "cat.txt")
            with open(cat, "w", encoding="utf-8") as f:
                for t in trimmed:
                    f.write(f"file '{t.replace(chr(92), '/')}'\n")

            oname = f"merged_{int(time.time())}_{uuid.uuid4().hex[:6]}.{output_format}"
            opath = os.path.join(out_dir, oname)
            p2 = subprocess.run(
                [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", cat,
                 "-c", "copy", "-movflags", "+faststart", opath],
                capture_output=True, text=True, timeout=600,
            )
            if p2.returncode != 0:
                raise RuntimeError("FFmpeg 合并失败。")
            print(f"[VideoMerger] Merged → {opath}")

            return {
                "ui": {"videos": [{"filename": oname, "subfolder": "", "type": "output"}]},
                "result": (InputImpl.VideoFromFile(opath) if InputImpl is not None else opath,),
            }
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
NODE_CLASS_MAPPINGS = {"RH_VideoMergerUI": RH_VideoMergerUI}
NODE_DISPLAY_NAME_MAPPINGS = {"RH_VideoMergerUI": "CP Video Merger 🎬"}


# ---------------------------------------------------------------------------
#  API
# ---------------------------------------------------------------------------

@PromptServer.instance.routes.post("/cp/video_merger/probe")
async def _rt_probe(request):
    try:
        body = await request.json()
        raw = str(body.get("path", "")).strip()
        if not raw:
            return web.json_response({"ok": False}, status=400)
        path = _resolve(raw)
        if not path or not os.path.isfile(path):
            return web.json_response({"ok": False, "error": "not found"}, status=404)
        info = _probe(path)
        if not info:
            return web.json_response({"ok": False}, status=500)
        return web.json_response({"ok": True, **info})
    except Exception as e:
        return web.json_response({"ok": False, "error": str(e)}, status=500)


@PromptServer.instance.routes.get("/cp/video_merger/thumb")
async def _rt_thumb(request):
    try:
        raw = request.query.get("path", "").strip()
        ts = float(request.query.get("t", "0.5"))
        if not raw:
            return web.Response(status=400)
        path = _resolve(raw)
        if not path or not os.path.isfile(path):
            return web.Response(status=404)
        data = _thumb_bytes(path, ts)
        if not data:
            return web.Response(status=500)
        return web.Response(body=data, content_type="image/jpeg")
    except Exception as e:
        return web.Response(status=500, text=str(e))
