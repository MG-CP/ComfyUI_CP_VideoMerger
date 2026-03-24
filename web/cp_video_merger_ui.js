import { app } from "../../scripts/app.js";

const NODE_NAME = "RH_VideoMergerUI";
const MAX = 20;
const VIDEO_PATH_RE = /\.(mp4|mov|mkv|webm|avi|m4v|flv|wmv)(\?.*)?$/i;

/* ==================================================================
   GLOBAL: Patch LiteGraph type matching so that "*" (wildcard) type
   can connect to ANY other type.  This is the same approach used by
   ComfyUI-Impact-Pack, Anything-Everywhere, and other popular packs.
   ================================================================== */

const _origIsValid = LiteGraph.isValidConnection;
LiteGraph.isValidConnection = function (type_a, type_b) {
  if (type_a === "*" || type_b === "*") return true;
  if (_origIsValid) return _origIsValid.apply(this, arguments);
  return type_a === type_b;
};

/* ==================================================================
   Widget hide / show — "converted-widget" trick (cross-version safe)
   ================================================================== */

function widgetsByName(node, name) {
  return (node.widgets || []).filter((x) => x.name === name);
}

function hideWidget(node, name) {
  const list = widgetsByName(node, name);
  if (!list.length) return;
  for (const w of list) {
    if (!w._cpOrigType || w._cpOrigType === "converted-widget") {
      w._cpOrigType = (w.type && w.type !== "converted-widget") ? w.type : "number";
    }
    w._cpHidden = true;
    w.hidden = true;
    w.type = "converted-widget";
    w.computeSize = () => [0, -4];
  }
}

function showWidget(node, name) {
  const list = widgetsByName(node, name);
  if (!list.length) return;
  for (const w of list) {
    if (!w._cpOrigType || w._cpOrigType === "converted-widget") {
      w._cpOrigType = "number";
    }
    w._cpHidden = false;
    w.hidden = false;
    w.type = w._cpOrigType || "number";
    delete w.computeSize;
  }
}

function findWidget(node, name) {
  return (node.widgets || []).find((w) => w.name === name) || null;
}

function isInputLinked(input) {
  if (!input) return false;
  if (input.link != null) return true;
  if (Array.isArray(input.links) && input.links.length > 0) return true;
  return false;
}

function getFirstLinkId(input) {
  if (!input) return null;
  if (input.link != null) return input.link;
  if (Array.isArray(input.links) && input.links.length > 0) return input.links[0];
  return null;
}

function getLinkedSourcePath(node, slotName) {
  const input = (node.inputs || []).find((x) => x.name === slotName);
  const linkId = getFirstLinkId(input);
  if (!input || linkId == null) return null;
  const link = app.graph?.links?.[linkId];
  if (!link) return null;
  const srcNode = app.graph.getNodeById(link.origin_id);
  if (!srcNode) return null;

  // Most loaders expose a widget like file/path/video_path/filename.
  const candidates = ["file", "path", "video_path", "filename", "filepath", "video"];
  for (const key of candidates) {
    const w = (srcNode.widgets || []).find((x) => x.name === key);
    if (!w) continue;
    const v = w.value;
    if (typeof v === "string" && v.trim()) return v.trim();
  }

  // Fallback: scan all string widgets and pick one that looks like a video path/name.
  for (const w of (srcNode.widgets || [])) {
    const v = w?.value;
    if (typeof v !== "string") continue;
    const s = v.trim();
    if (!s) continue;
    if (VIDEO_PATH_RE.test(s)) return s;
  }
  return null;
}

async function probeVideoDuration(path) {
  if (!path) return null;
  try {
    const resp = await fetch("/cp/video_merger/probe", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ path }),
    });
    if (!resp.ok) return null;
    const data = await resp.json();
    if (!data?.ok) return null;
    const dur = Number(data.duration);
    return Number.isFinite(dur) && dur > 0 ? dur : null;
  } catch {
    return null;
  }
}

async function autofillEndByDuration(node, index) {
  const endName = `video_${index}_end`;
  const endWidget = findWidget(node, endName);
  if (!endWidget) return;

  // Only auto-fill when current end is 0/unset; never override user value.
  const cur = Number(endWidget.value ?? 0);
  if (Number.isFinite(cur) && cur > 0) return;

  const srcPath = getLinkedSourcePath(node, `video_${index}`);
  if (!srcPath) return;
  const duration = await probeVideoDuration(srcPath);
  if (!duration) return;

  endWidget.value = Math.max(0, Number(duration.toFixed(3)));
  endWidget.callback?.(endWidget.value, node, endWidget);
  app.graph.setDirtyCanvas(true, true);
}

/* ==================================================================
   Dynamic slot management — show/hide video inputs & their widgets
   ================================================================== */

function syncNode(node) {
  const inputs = node.inputs || [];

  let maxConn = 0;
  for (const inp of inputs) {
    if (!inp.name?.match(/^video_\d+$/)) continue;
    if (isInputLinked(inp)) {
      const n = parseInt(inp.name.split("_")[1], 10);
      if (n > maxConn) maxConn = n;
    }
  }

  const target = Math.max(1, Math.min(maxConn + 1, MAX));

  // Remove excess unconnected video slots from the end
  for (let i = inputs.length - 1; i >= 0; i--) {
    const m = inputs[i].name?.match(/^video_(\d+)$/);
    if (!m) continue;
    const n = parseInt(m[1], 10);
    if (n > target && inputs[i].link == null) {
      node.removeInput(i);
    }
  }

  // Add missing video slots in correct order
  for (let i = 1; i <= target; i++) {
    const name = `video_${i}`;
    if (!node.inputs.find((x) => x.name === name)) {
      let insertIdx = node.inputs.length;
      for (let j = 0; j < node.inputs.length; j++) {
        const m2 = node.inputs[j].name?.match(/^video_(\d+)$/);
        if (m2 && parseInt(m2[1], 10) > i) { insertIdx = j; break; }
      }
      node.addInput(name, "*");
      const curIdx = node.inputs.length - 1;
      if (curIdx !== insertIdx && insertIdx < curIdx) {
        const item = node.inputs.splice(curIdx, 1)[0];
        node.inputs.splice(insertIdx, 0, item);
      }
    }
  }

  // 先全部隐藏，再按已连接槽位强制显示 start+end，避免第3个及以后丢显示
  for (let i = 1; i <= MAX; i++) {
    hideWidget(node, `video_${i}_start`);
    hideWidget(node, `video_${i}_end`);
  }
  for (let i = 1; i <= MAX; i++) {
    const inp = node.inputs.find((x) => x.name === `video_${i}`);
    if (isInputLinked(inp)) {
      showWidget(node, `video_${i}_start`);
      showWidget(node, `video_${i}_end`);
    }
  }

  requestAnimationFrame(() => {
    const sz = node.computeSize?.();
    if (sz) {
      node.size[0] = Math.max(node.size[0] || 0, sz[0], 300);
      node.size[1] = Math.max(sz[1], 80);
    }
    app.graph.setDirtyCanvas(true, true);
  });
}

/* ==================================================================
   Extension registration
   ================================================================== */

app.registerExtension({
  name: "cp.video-merger-ui",

  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE_NAME) return;

    /* Force-accept ANY connection on both inputs and outputs */
    nodeType.prototype.onConnectInput = function () { return true; };
    nodeType.prototype.onConnectOutput = function () { return true; };

    /* onNodeCreated: trim to 1 slot, hide all widgets */
    const _created = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function () {
      const r = _created?.apply(this, arguments);

      for (let i = this.inputs.length - 1; i >= 0; i--) {
        const name = this.inputs[i]?.name;
        if (name?.match(/^video_\d+$/) && name !== "video_1") {
          this.removeInput(i);
        }
      }
      for (let i = 1; i <= MAX; i++) {
        hideWidget(this, `video_${i}_start`);
        hideWidget(this, `video_${i}_end`);
      }

      requestAnimationFrame(() => {
        const sz = this.computeSize?.();
        if (sz) this.size = [Math.max(sz[0], 300), Math.max(sz[1], 80)];
        app.graph.setDirtyCanvas(true, true);
      });
      return r;
    };

    /* onConnectionsChange: dynamic add/remove */
    const _conn = nodeType.prototype.onConnectionsChange;
    nodeType.prototype.onConnectionsChange = function (type, idx, connected, linkInfo) {
      const r = _conn?.call(this, type, idx, connected, linkInfo);
      syncNode(this);
      if (type === 1 && connected) {
        const slotName = this.inputs?.[idx]?.name || "";
        const m = slotName.match(/^video_(\d+)$/);
        if (m) {
          const i = parseInt(m[1], 10);
          autofillEndByDuration(this, i);
        }
      }
      return r;
    };

    /* onConfigure: restore after workflow reload */
    const _cfg = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function (info) {
      const r = _cfg?.call(this, info);
      requestAnimationFrame(() => {
        syncNode(this);
        for (let i = 1; i <= MAX; i++) {
          const inp = this.inputs?.find((x) => x.name === `video_${i}`);
          if (isInputLinked(inp)) {
            autofillEndByDuration(this, i);
          }
        }
      });
      return r;
    };
  },
});
