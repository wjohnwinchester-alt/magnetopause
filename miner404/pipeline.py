from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
import hashlib
import io
import json
import math
from pathlib import Path
import re
import time
from typing import Any, Protocol, Unpack

import numpy as np
import openai
from openai import APIConnectionError, APIError, APITimeoutError
from openai.types.responses import Response
from openai.types.responses.response_create_params import ResponseCreateParamsBase
from PIL import Image
from witness_client import ExchangePending, RenderOptions, RenderRejected, RenderUnavailable, WitnessError

try:
    import httpx as _td_httpx
    _TD_TRANSPORT: tuple[type[BaseException], ...] = (_td_httpx.TransportError, ConnectionError, TimeoutError)
except ImportError:
    _TD_TRANSPORT = (ConnectionError, TimeoutError)

import sys as _sys
from . import geocost, last_length, lean, measure_own, native_overview, optical_pose, patch, photo, powfix, prompts, selector, texcost
from .budget import (
    CALL_LIMIT,
    CREDIT_LIMIT,
    MAX_WIRE_BYTES,
    WORKING_CEILING,
    Ledger,
    estimate_input_tokens,
    quote_call_pair,
    quote_input_tokens,
    quote_slot_hold,
)
from .codefix import fix_module
from .fallback import fallback_module
from .images import (
    data_url,
    normalize_target_square,
    object_closeup,
    object_square,
    photo_background,
    png_data_url,
    side_by_side,
    view_sheet,
    zoomed_views,
)
from .powfix import fix_unary_pow
from .stretch import stretches_by_edits, stretches_whole_object
from .versions import ACTIVE_PLAN, ASTRA63, SOL, EditSlot, ReviewSpec, StagePlan

T0_ID = 10
T1_ID = 11
REDRAFT_OFFSET = 1
REPAIR_ID = 30

VERTEX_LIMIT = 250_000
VERTEX_GOAL = 230_000

RENDER_WAITS = (5, 10, 20, 40)
RENDER_TIMEOUT_RETRIES = 2
RENDER_GATEWAY_WAITS = (5, 10, 15, 20)
RENDER_BUSY_RETRIES = 6
RENDER_THROTTLE_RETRIES = 16
RRA_GIVE_UPS = 4

OVERLOAD_WAITS = (5, 10, 15, 20)
OVERLOADED = (
    "Unusable provider response",
    "Recorded witness capture failed",
    "currently overloaded",
    "server_is_overloaded",
    "HTTP 429",
    "Error code: 500",
    "Error code: 502",
    "Error code: 503",
    "Error code: 504",
    "Bad Gateway",
    "Gateway Timeout",
    "HTTP 500",
    "HTTP 502",
    "HTTP 503",
    "HTTP 504",
)
CREDENTIAL_SIGNS = ("credential", "subscription")

FRONT_JUDGE = RenderOptions(
    thetas=(30, 330, 0, 0),
    phis=(0, 0, 15, -30),
    img_size=1024,
    gap=0,
    bg_color="ffffff",
    lighting="neutral",
)
LEAN_VIEW = replace(FRONT_JUDGE, img_size=512)
LEAN_SIZE_VIEW = RenderOptions(
    thetas=(0, 90),
    phis=(0, 0),
    img_size=256,
    cam_radius=80.0,
    cam_fov_deg=0.93,
    gap=0,
    bg_color="ffffff",
    lighting="neutral",
)
GRID_VIEW = RenderOptions(lighting="neutral")

_EXPORT = re.compile(r"export\s+default\s+function\s*(?:[A-Za-z_$][\w$]*\s*)?\(")
FACTORY_JS = Path(__file__).with_name("factory.js").read_text(encoding="utf-8").strip() + "\n\n"
FACTORY_LINES = FACTORY_JS.count("\n")
_LINE_REF = re.compile(r"\bline (\d+)(?![\d.])|\((\d+)(?=:\d+\))")

_WRAPPER_HELPERS = """
function __sanitize404(root) {
  const seen = new Set();
  root.traverse(function (node) {
    if (!Number.isFinite(node.position.x) || !Number.isFinite(node.position.y) || !Number.isFinite(node.position.z)) {
      node.position.set(
        Number.isFinite(node.position.x) ? node.position.x : 0,
        Number.isFinite(node.position.y) ? node.position.y : 0,
        Number.isFinite(node.position.z) ? node.position.z : 0
      );
    }
    if (!Number.isFinite(node.rotation.x) || !Number.isFinite(node.rotation.y) || !Number.isFinite(node.rotation.z)) {
      node.rotation.set(
        Number.isFinite(node.rotation.x) ? node.rotation.x : 0,
        Number.isFinite(node.rotation.y) ? node.rotation.y : 0,
        Number.isFinite(node.rotation.z) ? node.rotation.z : 0
      );
    }
    if (!Number.isFinite(node.quaternion.x) || !Number.isFinite(node.quaternion.y) || !Number.isFinite(node.quaternion.z) || !Number.isFinite(node.quaternion.w)) {
      node.quaternion.identity();
    }
    if (!(Number.isFinite(node.scale.x) && Number.isFinite(node.scale.y) && Number.isFinite(node.scale.z) &&
          Math.abs(node.scale.x) > 1e-9 && Math.abs(node.scale.y) > 1e-9 && Math.abs(node.scale.z) > 1e-9)) {
      node.scale.set(1, 1, 1);
    }
    if (!node.matrixAutoUpdate && !node.matrix.elements.every(Number.isFinite)) node.updateMatrix();
    if (node.isInstancedMesh && node.instanceMatrix && node.instanceMatrix.array) {
      const a = node.instanceMatrix.array;
      let dirtyInst = false;
      for (let inst = 0; inst < node.count; inst++) {
        const base = inst * 16;
        let basisOk = true;
        for (let k = 0; k < 12; k++) if (!Number.isFinite(a[base + k])) basisOk = false;
        if (!Number.isFinite(a[base + 15]) || a[base + 15] === 0) basisOk = false;
        if (!basisOk) {
          a[base] = 1; a[base + 1] = 0; a[base + 2] = 0; a[base + 3] = 0;
          a[base + 4] = 0; a[base + 5] = 1; a[base + 6] = 0; a[base + 7] = 0;
          a[base + 8] = 0; a[base + 9] = 0; a[base + 10] = 1; a[base + 11] = 0;
          a[base + 15] = 1;
          dirtyInst = true;
        }
        for (let k = 12; k <= 14; k++) {
          if (!Number.isFinite(a[base + k])) { a[base + k] = 0; dirtyInst = true; }
        }
      }
      if (dirtyInst) {
        node.instanceMatrix.needsUpdate = true;
        node.boundingBox = null;
        node.boundingSphere = null;
      }
    }
    const geometry = node.geometry;
    if (!geometry || !geometry.attributes || seen.has(geometry)) return;
    seen.add(geometry);
    for (const key of Object.keys(geometry.attributes)) {
      const attr = geometry.attributes[key];
      const arr = attr && (attr.isInterleavedBufferAttribute && attr.data ? attr.data.array : attr.array);
      if (!arr || typeof arr.length !== 'number') continue;
      let dirty = false;
      for (let i = 0; i < arr.length; i++) {
        if (!Number.isFinite(arr[i])) { arr[i] = 0; dirty = true; }
      }
      if (dirty) {
        attr.needsUpdate = true;
        if (key === 'position') { geometry.boundingBox = null; geometry.boundingSphere = null; }
      }
    }
  });
}

function __drawCalls404(root) {
  let count = 0;
  root.traverse(function (node) { if (node.isMesh || node.isLine || node.isPoints) count += 1; });
  return count;
}

function __mergeByMaterial404(THREE, root) {
  root.updateMatrixWorld(true);
  const byMaterial = new Map();
  const groups = [];
  root.traverse(function (node) {
    if (!node.isMesh || node.isInstancedMesh || !node.visible || node.children.length || Array.isArray(node.material)) return;
    const geometry = node.geometry;
    if (!geometry || !geometry.attributes.position) return;
    if (geometry.morphAttributes && Object.keys(geometry.morphAttributes).length) return;
    const names = Object.keys(geometry.attributes).sort();
    const key = names.map(function (n) { return n + ':' + geometry.attributes[n].itemSize; }).join(',');
    if (!byMaterial.has(node.material)) byMaterial.set(node.material, new Map());
    const byLayout = byMaterial.get(node.material);
    if (!byLayout.has(key)) { const group = { names: names, meshes: [] }; byLayout.set(key, group); groups.push(group); }
    byLayout.get(key).meshes.push(node);
  });
  const vector = new THREE.Vector3();
  const normalMatrix = new THREE.Matrix3();
  const merged = [], removed = [];
  for (const group of groups) {
    const meshes = group.meshes;
    if (meshes.length < 2) continue;
    let vertexCount = 0;
    let indexCount = 0;
    for (const mesh of meshes) {
      const geometry = mesh.geometry;
      vertexCount += geometry.attributes.position.count;
      indexCount += geometry.index ? geometry.index.count : geometry.attributes.position.count;
    }
    const arrays = {};
    for (const name of group.names) arrays[name] = new Float32Array(vertexCount * meshes[0].geometry.attributes[name].itemSize);
    const index = vertexCount > 65535 ? new Uint32Array(indexCount) : new Uint16Array(indexCount);
    let vertexOffset = 0;
    let indexOffset = 0;
    for (const mesh of meshes) {
      const geometry = mesh.geometry;
      const matrix = mesh.matrixWorld;
      normalMatrix.getNormalMatrix(matrix);
      const count = geometry.attributes.position.count;
      for (const name of group.names) {
        const attribute = geometry.attributes[name];
        const size = attribute.itemSize;
        const out = arrays[name];
        for (let i = 0; i < count; i++) {
          const base = (vertexOffset + i) * size;
          if (name === 'position' || name === 'normal') {
            vector.fromBufferAttribute(attribute, i);
            if (name === 'position') vector.applyMatrix4(matrix); else vector.applyNormalMatrix(normalMatrix);
            out[base] = vector.x; out[base + 1] = vector.y; out[base + 2] = vector.z;
          } else {
            out[base] = attribute.getX(i);
            if (size > 1) out[base + 1] = attribute.getY(i);
            if (size > 2) out[base + 2] = attribute.getZ(i);
            if (size > 3) out[base + 3] = attribute.getW(i);
          }
        }
      }
      const flip = matrix.determinant() < 0;
      const triangles = geometry.index ? geometry.index.count : count;
      for (let i = 0; i < triangles; i++) {
        const source = flip ? i - (i % 3) + [0, 2, 1][i % 3] : i;
        index[indexOffset + i] = (geometry.index ? geometry.index.getX(source) : source) + vertexOffset;
      }
      vertexOffset += count;
      indexOffset += triangles;
    }
    const combined = new THREE.BufferGeometry();
    for (const name of group.names) {
      combined.setAttribute(name, new THREE.BufferAttribute(arrays[name], meshes[0].geometry.attributes[name].itemSize));
    }
    combined.setIndex(new THREE.BufferAttribute(index, 1));
    for (const mesh of meshes) { removed.push([mesh.parent, mesh]); mesh.parent.remove(mesh); }
    merged.push(new THREE.Mesh(combined, meshes[0].material));
  }
  for (const mesh of merged) root.add(mesh);
  return () => {
    for (const mesh of merged) root.remove(mesh);
    for (const [p, mesh] of removed) p.add(mesh);
  };
}

function __vertices404(root) {
  let count = 0;
  root.traverse(function (node) {
    if ((node.isMesh || node.isLine || node.isPoints) && node.geometry && node.geometry.attributes && node.geometry.attributes.position) {
      count += node.geometry.attributes.position.count;
    }
  });
  return count;
}

function __like404(array, size) {
  return array instanceof Float32Array ? new Float32Array(size)
    : array instanceof Uint16Array ? new Uint16Array(size)
    : array instanceof Uint32Array ? new Uint32Array(size)
    : array instanceof Uint8Array ? new Uint8Array(size)
    : array instanceof Int8Array ? new Int8Array(size)
    : array instanceof Int16Array ? new Int16Array(size)
    : array instanceof Int32Array ? new Int32Array(size)
    : array instanceof Uint8ClampedArray ? new Uint8ClampedArray(size)
    : array instanceof Float64Array ? new Float64Array(size) : null;
}

function __pack404(THREE, root) {
  root.updateMatrixWorld(true);
  const sets = new Map(), uses = new Map();
  let count = 0;
  const same = (a, b) => a === b || (a && b && a.itemSize === b.itemSize &&
    a.normalized === b.normalized && a.array.length === b.array.length &&
    a.array.every((v, i) => v === b.array[i]));
  const keys = ['position', 'normal', 'uv'];
  root.traverse(n => {
    if (n.isInstancedMesh) count += n.count;
    const g = n.geometry, m = n.material, w = n.matrixWorld;
    if (g) uses.set(g, (uses.get(g) || 0) + 1);
    if (!n.isMesh || n.isInstancedMesh || n.isSkinnedMesh || n.isBatchedMesh || n.children.length ||
        !m || !m.isMeshStandardMaterial || m.transparent || m.transmission || m.wireframe ||
        n.layers.mask !== 1 || n.castShadow || n.receiveShadow || n.renderOrder ||
        !g || g.isInstancedBufferGeometry || g.groups.length || g.drawRange.start || g.drawRange.count !== Infinity ||
        Object.keys(g.morphAttributes).length || Object.keys(g.attributes).length !== 3 ||
        !keys.every(k => g.attributes[k] && g.attributes[k].isBufferAttribute &&
          !g.attributes[k].isInstancedBufferAttribute && g.attributes[k].array instanceof Float32Array) ||
        g.attributes.position.count < 1024 || (g.index && !g.index.isBufferAttribute)) return;
    for (let p = n; p; p = p.parent) if (!p.visible || p.renderOrder) return;
    const e = w.elements, axes = [0, 4, 8];
    if (e[3] || e[7] || e[11] || e[15] !== 1 || !(w.determinant() > 0) || !axes.every(i => axes.every(j =>
        Math.abs(e[i]*e[j]+e[i+1]*e[j+1]+e[i+2]*e[j+2]-(i===j ? 1 : 0)) < 1e-6))) return;
    if (!sets.has(m)) sets.set(m, []);
    const rows = sets.get(m);
    let row = rows.find(r => same(g.index, r.g.index) &&
      keys.every(k => same(g.attributes[k], r.g.attributes[k])));
    if (!row) { row = {g, nodes: []}; rows.push(row); }
    row.nodes.push(n);
  });
  for (const [mat, rows] of sets) for (const {g, nodes} of rows) {
    if (nodes.length < 2 || count + nodes.length > 50000) continue;
    const im = new THREE.InstancedMesh(g, mat, nodes.length);
    nodes.forEach((n, i) => { im.setMatrixAt(i, n.matrixWorld); n.parent.remove(n); });
    im.instanceMatrix.needsUpdate = true;
    root.add(im);
    count += nodes.length;
  }
  return uses;
}

function __weld404(THREE, root, uses) {
  const bits = new Float32Array(1);
  const word = new Uint32Array(bits.buffer);
  const done = new Set();
  root.traverse(function (node) {
    if (!(node.isMesh || node.isLine || node.isPoints)) return;
    const geometry = node.geometry;
    if (!geometry || !geometry.attributes || !geometry.attributes.position || done.has(geometry)) return;
    done.add(geometry);
    if (geometry.morphAttributes && Object.keys(geometry.morphAttributes).length) return;
    const count = geometry.attributes.position.count;
    const parts = [];
    for (const name of Object.keys(geometry.attributes)) {
      const attribute = geometry.attributes[name];
      const shared = attribute.isInterleavedBufferAttribute ? attribute.data : null;
      const array = shared ? shared.array : attribute.array;
      const size = attribute.itemSize;
      if (attribute.count !== count || !__like404(array, 0) || !(size >= 1)) return;
      const soft = uses && uses.get(geometry) === 1 && node.isMesh && !node.isInstancedMesh &&
        node.material && node.material.isMeshStandardMaterial && !node.material.transparent &&
        !node.material.transmission && !node.isSkinnedMesh && !attribute.normalized &&
        name === 'normal' && size === 3 && !shared && array instanceof Float32Array;
      const key = soft ? array.map(v => Math.round(v * 32768)) : array;
      parts.push({ name: name, attribute: attribute, raw: array, array: key, size: size,
        stride: shared ? shared.stride : size, offset: shared ? attribute.offset : 0 });
    }
    const old = geometry.index ? geometry.index.array : null;
    const length = old ? geometry.index.count : count;
    if (old) for (let j = 0; j < length; j++) if (!(old[j] < count)) return;
    let capacity = 16;
    while (capacity < count * 2) capacity *= 2;
    const mask = capacity - 1;
    const table = new Int32Array(capacity).fill(-1);
    const keep = new Uint32Array(count);
    const remap = new Uint32Array(count);
    let unique = 0;
    for (let i = 0; i < count; i++) {
      let h = 0x2545f491;
      for (const part of parts) {
        const base = i * part.stride + part.offset;
        for (let k = 0; k < part.size; k++) {
          bits[0] = part.array[base + k] + 0;
          h = Math.imul(h ^ word[0], 0x9e3779b1);
          h ^= h >>> 15;
        }
      }
      h = Math.imul(h ^ (h >>> 16), 0x85ebca6b);
      h ^= h >>> 13;
      let slot = h & mask;
      for (;;) {
        const found = table[slot];
        if (found < 0) {
          table[slot] = unique;
          keep[unique] = i;
          remap[i] = unique;
          unique += 1;
          break;
        }
        const first = keep[found];
        let same = true;
        for (const part of parts) {
          const a = first * part.stride + part.offset;
          const b = i * part.stride + part.offset;
          for (let k = 0; k < part.size && same; k++) same = part.array[a + k] === part.array[b + k];
          if (!same) break;
        }
        if (same) { remap[i] = found; break; }
        slot = (slot + 1) & mask;
      }
    }
    if (unique === count) return;
    for (const part of parts) {
      const out = __like404(part.raw, unique * part.size);
      for (let j = 0; j < unique; j++) {
        const from = keep[j] * part.stride + part.offset;
        for (let k = 0; k < part.size; k++) out[j * part.size + k] = part.raw[from + k];
      }
      geometry.setAttribute(part.name, new THREE.BufferAttribute(out, part.size, part.attribute.normalized));
    }
    const index = unique > 65535 ? new Uint32Array(length) : new Uint16Array(length);
    for (let j = 0; j < length; j++) index[j] = remap[old ? old[j] : j];
    geometry.setIndex(new THREE.BufferAttribute(index, 1));
  });
}

function __textures404(root) {
  const found = new Map();
  root.traverse(function (node) {
    const materials = node.material ? [].concat(node.material) : [];
    for (const material of materials) {
      for (const key of Object.keys(material)) {
        const value = material[key];
        if (value && value.isDataTexture && value.image && value.image.data) {
          if (!found.has(value)) found.set(value, []);
          found.get(value).push([material, key]);
        }
      }
    }
  });
  return found;
}

function __shrinkTextures404(THREE, root, limit) {
  for (let pass = 0; pass < 8; pass++) {
    const found = __textures404(root);
    let total = 0;
    let largest = null;
    for (const texture of found.keys()) {
      total += texture.image.data.byteLength;
      if (!largest || texture.image.data.byteLength > largest.image.data.byteLength) largest = texture;
    }
    if (total <= limit || !largest || largest.image.width < 16 || largest.image.height < 16) return;
    const width = largest.image.width;
    const height = largest.image.height;
    const data = largest.image.data;
    const channels = Math.round(data.length / (width * height));
    const halfWidth = Math.floor(width / 2);
    const halfHeight = Math.floor(height / 2);
    const size = halfWidth * halfHeight * channels;
    const out = data instanceof Float32Array ? new Float32Array(size)
      : data instanceof Uint16Array ? new Uint16Array(size) : new Uint8Array(size);
    for (let y = 0; y < halfHeight; y++) {
      for (let x = 0; x < halfWidth; x++) {
        for (let c = 0; c < channels; c++) {
          const a = ((2 * y) * width + 2 * x) * channels + c;
          const b = a + channels;
          const d = a + width * channels;
          out[(y * halfWidth + x) * channels + c] = (data[a] + data[b] + data[d] + data[d + channels]) / 4;
        }
      }
    }
    const smaller = new THREE.DataTexture(out, halfWidth, halfHeight, largest.format, largest.type);
    smaller.wrapS = largest.wrapS;
    smaller.wrapT = largest.wrapT;
    smaller.magFilter = largest.magFilter;
    smaller.minFilter = largest.minFilter;
    smaller.generateMipmaps = largest.generateMipmaps;
    smaller.colorSpace = largest.colorSpace;
    smaller.flipY = largest.flipY;
    smaller.repeat.copy(largest.repeat);
    smaller.offset.copy(largest.offset);
    smaller.needsUpdate = true;
    for (const [material, key] of found.get(largest)) material[key] = smaller;
  }
}
"""

_BAKE_FUNCTION = """
function __finiteMat404(mat) {
  const el = mat.elements;
  for (let i = 0; i < 16; i++) if (!Number.isFinite(el[i])) return false;
  const det = mat.determinant();
  return Number.isFinite(det) && Math.abs(det) > 1e-12;
}

function __spatialBake404(THREE, root) {
  root.updateMatrixWorld(true);
  let vertices = 0;
  let safe = true;
  const probe = new THREE.Matrix4();
  root.traverse(function (node) {
    const isShape = node.isMesh || node.isLine || node.isPoints;
    if (!isShape || !node.geometry || !node.geometry.attributes || !node.geometry.attributes.position) return;
    if (!__finiteMat404(node.matrixWorld)) { safe = false; return; }
    if (node.isInstancedMesh) {
      for (let i = 0; i < node.count; i++) {
        node.getMatrixAt(i, probe);
        if (!__finiteMat404(probe) || probe.determinant() < 0) { safe = false; return; }
      }
    } else {
      vertices += node.geometry.attributes.position.count;
    }
  });
  if (!safe || vertices > 250000) return;
  const instance = new THREE.Matrix4();
  const offset = new THREE.Matrix4();
  const places = new Map();
  const reversed = function (geometry) {
    const count = geometry.index ? geometry.index.count : geometry.attributes.position.count;
    const order = new Uint32Array(count - (count % 3));
    for (let i = 0; i < order.length; i++) {
      const corner = i - (i % 3) + [0, 2, 1][i % 3];
      order[i] = geometry.index ? geometry.index.getX(corner) : corner;
    }
    geometry.setIndex(new THREE.BufferAttribute(order, 1));
    return geometry;
  };
  root.traverse(function (node) {
    const isShape = node.isMesh || node.isLine || node.isPoints;
    if (!isShape || !node.geometry || !node.geometry.attributes.position) return;
    const place = new THREE.Vector3().setFromMatrixPosition(node.matrixWorld);
    places.set(node, place);
    offset.makeTranslation(-place.x, -place.y, -place.z);
    if (node.isInstancedMesh) {
      for (let i = 0; i < node.count; i++) {
        node.getMatrixAt(i, instance);
        node.setMatrixAt(i, instance.premultiply(node.matrixWorld).premultiply(offset));
      }
      node.instanceMatrix.needsUpdate = true;
      node.boundingBox = null;
      node.boundingSphere = null;
      if (node.matrixWorld.determinant() < 0) node.geometry = reversed(node.geometry.clone());
      return;
    }
    let geometry = node.geometry.clone();
    geometry.applyMatrix4(node.matrixWorld);
    geometry.applyMatrix4(offset);
    if (node.isMesh && node.matrixWorld.determinant() < 0) geometry = reversed(geometry);
    node.geometry = geometry;
  });
  root.traverse(function (node) {
    const place = places.get(node);
    let up = new THREE.Vector3();
    for (let p = node.parent; p && p !== root.parent; p = p.parent) {
      const q = places.get(p);
      if (q) { up = q; break; }
    }
    if (place) node.position.copy(place).sub(up); else node.position.set(0, 0, 0);
    node.quaternion.identity();
    node.scale.set(1, 1, 1);
    node.updateMatrix();
  });
  root.updateMatrixWorld(true);
  return true;
}

function __lensActive404(m) {
  return m && m.transmission > 0 && m.thickness > 0;
}
function __lensUnit404(node) {
  const v = node.matrixWorld.elements;
  const x = Math.hypot(v[0], v[1], v[2]);
  const y = Math.hypot(v[4], v[5], v[6]);
  const z = Math.hypot(v[8], v[9], v[10]);
  if (!(x > 0 && Number.isFinite(x+y+z)) ||
      Math.max(Math.abs(y-x), Math.abs(z-x)) > 1e-8*x) return 0;
  return Math.abs(x-1) < 1e-9 ? 1 : Number(x.toPrecision(12));
}
function __lensCopy404(m, u, cache) {
  if (u === 1 || !__lensActive404(m)) return m;
  let table = cache.get(m);
  if (!table) { table = new Map(); cache.set(m, table); }
  if (!table.has(u)) {
    const lens = m.clone();
    lens.thickness = m.thickness * u;
    table.set(u, lens);
  }
  return table.get(u);
}
function __bake404(THREE, root) {
  if (root.parent) return;
  root.updateMatrixWorld(true);
  const lengths = new Map();
  const swaps = new Map();
  let ok = true;
  root.traverse(function (node) {
    if (!ok || !node.isMesh || !node.material) return;
    const ms = Array.isArray(node.material) ? node.material : [node.material];
    if (!ms.some(__lensActive404)) return;
    const u = __lensUnit404(node);
    if (!u) { ok = false; return; }
    if (u === 1) return;
    for (const m of ms) {
      if (__lensActive404(m) && !(Number.isFinite(m.thickness*u) && m.thickness*u > 0)) {
        ok = false; return;
      }
    }
    const list = ms.map(m => __lensCopy404(m, u, lengths));
    swaps.set(node, Array.isArray(node.material) ? list : list[0]);
  });
  if (!ok || !__spatialBake404(THREE, root)) return;
  for (const [node, value] of swaps) node.material = value;
}
"""


def chain_wrapper(
    fill: float = 0.999,
    outline_fit: bool = True,
    *,
    dyaw: int = 0,
    pitch: int | None = None,
) -> str:
    bake_decl = _BAKE_FUNCTION if outline_fit else ""
    pbr_hook = (
        "  {\n"
        "    const seenMat404 = new Set();\n"
        "    asset.traverse(function (o) {\n"
        "      const mats = Array.isArray(o.material) ? o.material : (o.material ? [o.material] : []);\n"
        "      for (const m of mats) {\n"
        "        if (!m || seenMat404.has(m)) continue;\n"
        "        seenMat404.add(m);\n"
        "        if (typeof m.roughness === 'number' && m.roughness >= 0.25 && m.roughness <= 0.88) {\n"
        "          m.roughness = Math.min(0.92, Math.max(0.08, 0.14 + 0.68 * (m.roughness - 0.14)));\n"
        "        }\n"
        "      }\n"
        "    });\n"
        "  }\n"
        if getattr(ACTIVE_PLAN, "enable_pbr_roughness", False)
        else ""
    )
    bake_call = ("  __bake404(THREE, asset);\n" + pbr_hook) if outline_fit else ""
    post_pose_bake = "  if (root.rotation.x !== 0 || yawGroup.rotation.y !== 0) __bake404(THREE, root);\n" if outline_fit else ""
    yaw_line = f"  yawGroup.rotation.y = {int(dyaw)} * Math.PI / 180;\n" if dyaw else ""
    if pitch is None:
        pitch_lines = (
            "  const wide404 = Math.max(preSize.x, preSize.z);\n"
            "  if (wide404 > 0 && preSize.y < 0.50 * wide404 &&\n"
            "      Math.min(preSize.x, preSize.z) >= 0.25 * wide404) {\n"
            "    root.rotation.x = 15 * Math.PI / 180;\n"
            "  }\n"
        )
    elif int(pitch) != 0:
        pitch_lines = f"  root.rotation.x = {int(pitch)} * Math.PI / 180;\n"
    else:
        pitch_lines = ""

    entry = (
        "\nexport default function generate(THREE) {\n"
        "  const asset = new THREE.Group();\n"
        "  asset.add(__asset404(THREE));\n"
        "  __sanitize404(asset);\n"
        "  const undo = __drawCalls404(asset) > 200 ? __mergeByMaterial404(THREE, asset) : null;\n"
        "  if (__vertices404(asset) > 180000) __weld404(THREE, asset);\n"
        "  if (__vertices404(asset) > 250000) {\n"
        "    if (undo) undo();\n"
        "    const uses = __pack404(THREE, asset);\n"
        "    if (__drawCalls404(asset) > 200) __mergeByMaterial404(THREE, asset);\n"
        "    if (undo) __weld404(THREE, asset);\n"
        "    if (__vertices404(asset) > 250000) __weld404(THREE, asset, uses);\n"
        "  }\n"
        "  __shrinkTextures404(THREE, asset, 4100000);\n"
        f"{bake_call}"
        "  const preBox = new THREE.Box3().setFromObject(asset, true);\n"
        "  const preSize = preBox.getSize(new THREE.Vector3());\n"
        "  const preExtent = Math.max(preSize.x, preSize.y, preSize.z);\n"
        "  if (!(preExtent > 0 && Number.isFinite(preExtent))) {\n"
        "    throw new Error('EMPTY_OR_NONFINITE_BOUNDS');\n"
        "  }\n"
        "  const preCenter = preBox.getCenter(new THREE.Vector3());\n"
        "  asset.position.set(-preCenter.x, -preCenter.y, -preCenter.z);\n"
        "  const yawGroup = new THREE.Group();\n"
        "  yawGroup.add(asset);\n"
        f"{yaw_line}"
        "  const root = new THREE.Group();\n"
        "  root.add(yawGroup);\n"
        f"{pitch_lines}"
        "  root.updateMatrixWorld(true);\n"
        f"{post_pose_bake}"
        "  const box = new THREE.Box3().setFromObject(root);\n"
        "  const size = box.getSize(new THREE.Vector3());\n"
        "  const extent = Math.max(size.x, size.y, size.z);\n"
        "  if (!(extent > 0 && Number.isFinite(extent))) {\n"
        "    throw new Error('EMPTY_OR_NONFINITE_BOUNDS');\n"
        "  }\n"
        "  const center = box.getCenter(new THREE.Vector3());\n"
        f"  const scale = {fill} / extent;\n"
        "  root.scale.setScalar(scale);\n"
        "  root.position.set(-center.x * scale, -center.y * scale, -center.z * scale);\n"
        "  return root;\n"
        "}\n"
    )
    return _WRAPPER_HELPERS + bake_decl + entry


def wrap_module(
    raw: str,
    *,
    fill: float = 0.999,
    outline_fit: bool = True,
    dyaw: int = 0,
    pitch: int | None = None,
) -> str | None:
    norm = (raw or "").replace("\r\n", "\n").strip()
    if not norm or not _EXPORT.search(norm):
        return None
    asset_js = _EXPORT.sub("function __asset404(", norm, count=1)
    return FACTORY_JS + asset_js + "\n" + chain_wrapper(fill, outline_fit, dyaw=dyaw, pitch=pitch)


_SUPPORT_LINE_RE = re.compile(r"^[ \t]*//[ \t]*@support\b(.*)$", re.M)
_SUPPORT_VALID_RE = re.compile(r"^[ \t]+(upright|grounded|free|unknown)[ \t]*$")


def parse_support_mode(text: str) -> str:
    norm = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    hits = list(_SUPPORT_LINE_RE.finditer(norm))
    if len(hits) != 1:
        return "unknown"
    m = _SUPPORT_VALID_RE.match(hits[0].group(1))
    return m.group(1) if m is not None else "unknown"


def extract_source(text: str) -> str | None:
    full = (text or "").strip()
    norm_full = full.replace("\r\n", "\n").replace("\r", "\n")
    all_hits = list(_SUPPORT_LINE_RE.finditer(norm_full))
    outer_sup = parse_support_mode(full) if len(all_hits) == 1 else "unknown"
    raw = full
    fences = [b for b in re.findall(r"```(?:javascript|js|mjs)?[^\n]*\n([\s\S]*?)```", raw) if _EXPORT.search(b)]
    if fences:
        raw = fences[-1].strip()
    if not _EXPORT.search(raw):
        return None
    if len(all_hits) > 1:
        raw = _SUPPORT_LINE_RE.sub("// @support unknown", raw)
    elif not _SUPPORT_LINE_RE.search(raw) and outer_sup != "unknown":
        raw = f"// @support {outer_sup}\n{raw}"
    return raw


def library_lines_removed(errors: str) -> str:
    def back(m: re.Match[str]) -> str:
        n = int(m.group(1) or m.group(2))
        if n <= FACTORY_LINES:
            return m.group(0)
        return f"line {n - FACTORY_LINES}" if m.group(1) else f"({n - FACTORY_LINES}"

    return _LINE_REF.sub(back, errors)


def vertex_count(errors: str) -> int:
    try:
        found = json.loads(errors)
        rules = {str(failure["rule"]) for failure in found["failures"]}
        count = (found.get("metrics") or {}).get("vertices")
        if not isinstance(count, int):
            count = int(str(found["failures"][0]["detail"]).split(">")[0].strip())
    except (ValueError, TypeError, KeyError, AttributeError, IndexError):
        return 0
    return count if rules == {"VERTEX_LIMIT_EXCEEDED"} and count > VERTEX_LIMIT else 0


def judge_shots(front: bytes) -> list[bytes]:
    image = Image.open(io.BytesIO(front)).convert("RGB")
    width, height = image.size
    if width < 64 or height < 64 or (width % 2) != 0 or (height % 2) != 0:
        raise ValueError(f"Invalid front sheet dimensions: {width}x{height}")
    arr = np.asarray(image, dtype=np.int32)
    if int((255 - arr).max()) <= 6:
        raise ValueError("Blank white render sheet")
    shots: list[bytes] = []
    for x, y in ((0, 0), (width // 2, 0), (0, height // 2), (width // 2, height // 2)):
        buffer = io.BytesIO()
        image.crop((x, y, x + width // 2, y + height // 2)).save(buffer, "PNG")
        shots.append(buffer.getvalue())
    return shots


def grid_of(tiles: list[bytes], options: RenderOptions) -> bytes:
    count = len(tiles)
    cols = math.ceil(math.sqrt(count))
    rows = math.ceil(count / cols)
    size, gap = options.img_size, options.gap
    sheet = Image.new("RGBA", (cols * size + (cols - 1) * gap, rows * size + (rows - 1) * gap), (0, 0, 0, 255))
    for index, tile in enumerate(tiles):
        image = Image.open(io.BytesIO(tile)).convert("RGBA")
        sheet.paste(image, ((index % cols) * (size + gap), (index // cols) * (size + gap)))
    buffer = io.BytesIO()
    sheet.save(buffer, "PNG")
    return buffer.getvalue()


def readable(text: object) -> bool:
    s = str(text).strip()
    return bool(s) and "illegible" not in s.lower() and not (s.startswith("[") and s.endswith("]"))


def text_key(text: object) -> str:
    return "".join(str(text).split()).casefold()


_FORBIDDEN_THREE_MEMBERS = frozenset(("DataUtils", "EquirectangularReflectionMapping"))


def _unsupported_three_member(raw: str) -> str:
    toks = powfix._tokens(raw)
    if toks is None:
        return ""
    for idx, (kind, s, e) in enumerate(toks):
        if kind != "word":
            continue
        word = raw[s:e]
        if word in _FORBIDDEN_THREE_MEMBERS and idx >= 1 and toks[idx - 1][0] == "p" and raw[toks[idx - 1][1] : toks[idx - 1][2]] == ".":
            return word
    return ""


def _sanitize_review_text(raw: object, max_bytes: int = 260) -> str:
    s = "".join(ch if ch >= " " else " " for ch in str(raw or ""))
    for bad in ("<<<<", "====", ">>>>", "```"):
        s = s.replace(bad, " ")
    s = " ".join(s.split()).strip()
    if not s:
        return ""
    enc = s.encode("utf-8")
    if len(enc) <= max_bytes:
        return s
    return enc[:max_bytes].decode("utf-8", errors="ignore").rstrip()


@dataclass(frozen=True)
class ReviewFinding:
    valid: bool = False
    dispatched: bool = False
    primary: str = ""
    secondary: str = ""
    angles: tuple[int, int] = (0, 1)
    outcome: str = "skipped"


def _flagged(raw: str) -> bool:
    return stretches_whole_object(raw) or stretches_by_edits(raw)


def _light(raw: str) -> bool:
    work = texcost.texture_work(raw)
    if work is None or work.ms >= texcost.LIMIT_MS:
        return False
    cost = geocost.geometry_work(raw)
    return cost is None or cost.ms < geocost.LIMIT_MS


def _render_capped() -> RenderRejected:
    return RenderRejected(json.dumps({"error": "RENDER_CAP: the per-image preview render allowance is spent."}))


def _render_timeout() -> RenderRejected:
    detail = "RENDER_TIMEOUT: the renderer could not finish this module in time. Make it lighter: "
    return RenderRejected(json.dumps({"error": detail + "fewer meshes, fewer vertices, lower segment counts."}))


class CallFailed(Exception):
    pass


_PRIORITY_TRANSPORT_ERRORS: tuple[type[BaseException], ...] = (
    ExchangePending,
    WitnessError,
    APIConnectionError,
    APITimeoutError,
    openai.AuthenticationError,
    openai.PermissionDeniedError,
    *_TD_TRANSPORT,
)


class ModelCalls(Protocol):
    def create(self, *, request_id: int = 0, **params: Unpack[ResponseCreateParamsBase]) -> Response: ...


class Renderer(Protocol):
    def render(self, source: str, options: RenderOptions) -> bytes: ...


class PatientRenderer:
    def __init__(self, renderer: Renderer, ledger: Ledger) -> None:
        self._renderer = renderer
        self.ledger = ledger
        self.gateway_codes: tuple[int, ...] = (500, 502, 504)
        self._cache: dict[str, bytes] = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.refused = 0
        self.exceeded = 0
        self.give_ups = 0

    @staticmethod
    def cache_key(source: str, options: RenderOptions) -> str:
        return hashlib.sha256(json.dumps([options.query(), source], sort_keys=True).encode("utf-8")).hexdigest()

    def remaining_unreserved(self) -> int:
        holds_r = self.ledger.remaining_holds().renders
        return max(0, self.ledger.render_limit - self.ledger.used_renders - holds_r)

    def render(self, source: str, options: RenderOptions, slot: str = "") -> bytes:
        key = self.cache_key(source, options)
        cached = self._cache.get(key)
        if cached is not None:
            self.cache_hits += 1
            return cached
        self.cache_misses += 1
        img = self._tiled(source, options, slot)
        self._cache[key] = img
        return img

    def _tiled(self, source: str, options: RenderOptions, slot: str) -> bytes:
        try:
            return self._single_counted(source, options, slot)
        except RenderRejected as rejection:
            if len(options.thetas) < 2 or "RENDER_TIMEOUT:" not in rejection.detail_json:
                raise
        tiles = [
            self._single_counted(source, replace(options, thetas=(theta,), phis=(phi,)), slot)
            for theta, phi in zip(options.thetas, options.phis, strict=True)
        ]
        return grid_of(tiles, options)

    def _single_counted(self, source: str, options: RenderOptions, slot: str) -> bytes:
        key = self.cache_key(source, options)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        out = self._patient(source, options, slot)
        self._cache[key] = out
        return out

    def _debit_attempt(self, slot: str) -> None:
        if not self.ledger.record_render(slot):
            self.refused += 1
            raise _render_capped()

    def _give_up(self, error: Exception) -> RenderRejected:
        if self.give_ups >= RRA_GIVE_UPS:
            if isinstance(error, RenderUnavailable):
                raise error
            raise RenderUnavailable(f"Renderer request failed: {error}") from error
        self.give_ups += 1
        return _render_timeout()

    def _patient(self, source: str, options: RenderOptions, slot: str) -> bytes:
        waits = iter(RENDER_WAITS)
        timeouts = 0
        throttled = 0
        busy_tries = 0
        gateway = 0
        busy = 2
        while True:
            self._debit_attempt(slot)
            try:
                return self._renderer.render(source, options)
            except RenderRejected as rejection:
                timeouts += 1
                if "TIMEOUT_EXCEEDED" in rejection.detail_json:
                    self.exceeded += 1
                if "TIMEOUT_EXCEEDED" not in rejection.detail_json or timeouts > RENDER_TIMEOUT_RETRIES:
                    raise
            except RenderUnavailable as error:
                response = getattr(error.__cause__, "response", None)
                code = getattr(response, "status_code", None)
                if code in self.gateway_codes:
                    gateway += 1
                    if gateway > len(RENDER_GATEWAY_WAITS):
                        raise self._give_up(error) from error
                    time.sleep(RENDER_GATEWAY_WAITS[gateway - 1])
                    continue
                if code == 503:
                    busy_tries += 1
                    if busy_tries > RENDER_BUSY_RETRIES:
                        raise
                    time.sleep(busy)
                    busy = min(busy * 2, 10)
                    continue
                if code == 429:
                    throttled += 1
                    if throttled > RENDER_THROTTLE_RETRIES:
                        raise
                    time.sleep(busy)
                    busy = min(busy * 2, 10)
                    continue
                wait = next(waits, None)
                if wait is None:
                    if code is None:
                        raise self._give_up(error) from error
                    raise
                time.sleep(wait)
            except (ExchangePending, WitnessError):
                raise
            except Exception as error:
                status = getattr(getattr(error, "response", None), "status_code", None)
                if status == 429:
                    throttled += 1
                    if throttled > RENDER_THROTTLE_RETRIES:
                        raise
                    time.sleep(busy)
                    busy = min(busy * 2, 10)
                    continue
                if status not in self.gateway_codes:
                    raise
                gateway += 1
                if gateway > len(RENDER_GATEWAY_WAITS):
                    raise self._give_up(error) from error
                time.sleep(RENDER_GATEWAY_WAITS[gateway - 1])


@dataclass
class Candidate:
    name: str
    raw: str
    source: str
    front: bytes
    sides: bytes
    shots: list[bytes]
    dyaw: int = 0
    pitch: int | None = None
    support_mode: str = "unknown"
    editor_paint: bytes | None = None
    views: list[bytes] = field(default_factory=list)

    @property
    def raw_sha256(self) -> str:
        return hashlib.sha256(self.raw.encode("utf-8")).hexdigest()

    @property
    def source_sha256(self) -> str:
        return hashlib.sha256(self.source.encode("utf-8")).hexdigest()


def assert_shipped_identity(winner: Candidate | tuple[str, str], shipped: str) -> None:
    shipped_sha = hashlib.sha256(shipped.encode("utf-8")).hexdigest()
    if isinstance(winner, tuple):
        exp_src, exp_sha = winner
    else:
        exp_src, exp_sha = winner.source, winner.source_sha256
    if shipped != exp_src or shipped_sha != exp_sha:
        raise RuntimeError(f"Post-gate source drift detected: {shipped_sha} != {exp_sha}")


@dataclass
class TargetBrief:
    main_object: str = ""
    view: str = "unknown"
    support: str = "unknown"
    visible_top: bool = False
    confirmed_texts: tuple[str, ...] = ()
    confirmed_counts: tuple[tuple[str, int], ...] = ()

    def count_labels(self) -> tuple[str, ...]:
        return tuple(f"{cnt}x {part}" for part, cnt in self.confirmed_counts)

    def format_for_draft(self) -> str:
        notes: list[str] = []
        if self.confirmed_counts:
            joined = ", ".join(f"{cnt} {part}" for part, cnt in self.confirmed_counts)
            notes.append(f"Confirmed repeated part counts: {joined}.")
        if self.confirmed_texts:
            joined_t = ", ".join(f'"{t}"' for t in self.confirmed_texts)
            notes.append(f"Confirmed legible text/markings to reproduce accurately: {joined_t}.")
        return ("\n\n" + " ".join(notes)) if notes else ""


class Pipeline:
    def __init__(
        self,
        image: bytes,
        seed: int,
        calls: ModelCalls,
        renderer: Renderer,
        *,
        gate_selector: selector.Selector | None = None,
    ) -> None:
        self.image = image
        self.seed = seed
        self._calls = calls
        self.ledger = Ledger(render_limit=ACTIVE_PLAN.render_cap)
        self.renderer = PatientRenderer(renderer, self.ledger)
        self.selector: selector.Selector = gate_selector or selector.PairwiseSolSelector()

        self.target_url = data_url(image)
        self.judge_target_url = data_url(normalize_target_square(image, 1024))
        self.slanted = photo.slanted_long_object(image)
        self.photo_bg = photo_background(image)
        self.photo_sq = object_square(image)
        self.photo_ref = measure_own.photo_reference(image)
        self.closeup_bytes = object_closeup(image)
        self.closeup_url = data_url(self.closeup_bytes) if self.closeup_bytes is not None else None

        self.committed_winner: tuple[str, str] | None = None
        self.locked_support_mode: str | None = None
        self.final_support_mode: str = "unknown"
        self.contradictory_angles: frozenset[int] = frozenset()
        self.draft_saved_nominal = 0
        self.repair_available = False
        self.pose_locked = True
        self.reviews_by_sha: dict[str, ReviewFinding] = {}
        self.seen_raw_digests: set[str] = set()
        self.done_entries: list[patch.HistoryEntry] = []
        self.avoid_entries: list[patch.HistoryEntry] = []
        self._history_seq = 0
        self.survivor_penalties_x2: dict[int, int] = {}
        self.open_issues: tuple[str, ...] = ()
        self.open_issues_sha: str = ""
        self.stage_output_tokens: dict[int, int] = {}
        self.over_cap_events: list[tuple[int, int, int]] = []
        self.last_slot_outcome: str = ""

    def _commit_winner(self, cand: Candidate) -> None:
        snap_src = str(cand.source)
        snap_sha = hashlib.sha256(snap_src.encode("utf-8")).hexdigest()
        self.committed_winner = (snap_src, snap_sha)
        if self.locked_support_mode is None:
            self.locked_support_mode = cand.support_mode
        self.final_support_mode = self.locked_support_mode

    def _record_history(self, stage_index: int, kind: str, summary: str) -> None:
        self._history_seq += 1
        entry = patch.HistoryEntry(
            stage_index=stage_index,
            kind=kind,
            insertion_index=self._history_seq,
            text=summary,
        )
        if kind == "DONE":
            self.done_entries.append(entry)
            self.done_entries = self.done_entries[-3:]
            self.avoid_entries.clear()
        else:
            self.avoid_entries.append(entry)
            self.avoid_entries = self.avoid_entries[-2:]

    def _active_locked_texts(self, brief: TargetBrief, raw_js: str) -> tuple[str, ...]:
        if not brief.confirmed_texts:
            return ()
        info = patch._extract_lock_bindings(raw_js, brief.confirmed_texts)
        if info is None:
            return ()
        exact_counts, sub_counts, _ = info
        return tuple(t for t in brief.confirmed_texts if exact_counts.get(t, 0) > 0 or sub_counts.get(t, 0) > 0)

    @staticmethod
    def _is_completed(resp: Response | None) -> bool:
        if resp is None:
            return False
        return getattr(resp, "status", None) == "completed" and getattr(resp, "usage", None) is not None

    def _invoke_single(
        self,
        *,
        request_id: int,
        model: str,
        instructions: str,
        content: list[dict[str, Any]],
        effort: str,
        max_output_tokens: int,
        text_schema: dict[str, Any] | None = None,
    ) -> Response | None:
        params: dict[str, Any] = {
            "model": model,
            "store": False,
            "service_tier": "default",
            "instructions": instructions,
            "input": [{"role": "user", "content": content}],
            "reasoning": {"effort": effort},
            "max_output_tokens": max_output_tokens,
        }
        if text_schema is not None:
            params["text"] = text_schema

        waits = iter(OVERLOAD_WAITS)
        resp: Response | None = None
        while True:
            try:
                resp = self._calls.create(request_id=request_id, **params)
                break
            except (openai.AuthenticationError, openai.PermissionDeniedError):
                self.ledger.mark_dispatched_unknown(request_id)
                raise
            except (APIConnectionError, APITimeoutError, *_TD_TRANSPORT):
                self.ledger.mark_dispatched_unknown(request_id)
                raise
            except (ExchangePending, WitnessError) as exc:
                msg = str(exc)
                if any(s in msg.lower() for s in CREDENTIAL_SIGNS):
                    self.ledger.mark_dispatched_unknown(request_id)
                    raise
                if any(tag in msg for tag in OVERLOADED):
                    w = next(waits, None)
                    if w is not None:
                        time.sleep(w)
                        continue
                self.ledger.mark_dispatched_unknown(request_id)
                raise
            except openai.APIStatusError as exc:
                msg = str(exc)
                if any(tag in msg for tag in OVERLOADED):
                    w = next(waits, None)
                    if w is not None:
                        time.sleep(w)
                        continue
                self.ledger.cancel_unsent(request_id)
                return None
            except APIError as exc:
                msg = str(exc)
                if any(tag in msg for tag in OVERLOADED):
                    w = next(waits, None)
                    if w is not None:
                        time.sleep(w)
                        continue
                self.ledger.mark_dispatched_unknown(request_id)
                raise CallFailed(f"Provider stream error on request_id={request_id}: {msg}") from exc
            except BaseException:
                self.ledger.mark_dispatched_unknown(request_id)
                raise

        usage = getattr(resp, "usage", None)
        self.ledger.settle_call(request_id, model, usage)
        if usage is None:
            raise CallFailed(f"Missing usage on completed call request_id={request_id}")
        out_tok = usage.get("output_tokens") if isinstance(usage, dict) else getattr(usage, "output_tokens", 0)
        if type(out_tok) is int:
            self.stage_output_tokens[request_id] = out_tok
            if out_tok > max_output_tokens:
                self.over_cap_events.append((request_id, out_tok, max_output_tokens))
        return resp

    def _execute_parallel_batch(
        self,
        tasks: Sequence[tuple[int, Callable[[], Response | None]]],
        *,
        max_workers: int,
    ) -> dict[int, Response | None]:
        results: dict[int, Response | None] = {}
        errors: list[tuple[int, BaseException]] = []
        ordered_futs: list[tuple[int, Future[Response | None]]] = []
        with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(tasks))), thread_name_prefix="miner404-b") as pool:
            for req_id, fn in tasks:
                ordered_futs.append((req_id, pool.submit(fn)))
            for req_id, fut in ordered_futs:
                try:
                    results[req_id] = fut.result()
                except BaseException as exc:
                    errors.append((req_id, exc))
        if errors:
            transport_errs = [(rid, e) for rid, e in errors if isinstance(e, _PRIORITY_TRANSPORT_ERRORS)]
            if transport_errs:
                transport_errs.sort(key=lambda item: item[0])
                raise transport_errs[0][1]
            errors.sort(key=lambda item: item[0])
            raise errors[0][1]
        return results

    def _prebook_backbone(self, plan: StagePlan) -> dict[str, EditSlot]:
        self.ledger = Ledger(
            working_ceiling=plan.working_ceiling,
            guarded_ceiling=plan.guarded_ceiling,
            hard_limit=CREDIT_LIMIT,
            call_limit=CALL_LIMIT,
            render_limit=plan.render_cap,
        )
        self.renderer.ledger = self.ledger
        self.pose_locked = True
        self.reviews_by_sha.clear()
        self.repair_available = True

        t_n, t_g = quote_call_pair(plan.t0_model, plan.t0_in_cap, plan.t0_out_cap, is_vote=False)
        self.ledger.prebook("T0_T1", 2 * t_n, calls=2, renders=0, guarded=2 * t_g)

        d_hold = quote_slot_hold(plan.draft.model, plan.draft.in_cap, plan.draft.out_cap, renders=4)
        self.ledger.prebook("D", d_hold.nominal, calls=d_hold.calls, renders=d_hold.renders, guarded=d_hold.guarded)

        slot_map: dict[str, EditSlot] = {}
        for idx, slot in enumerate(plan.mandatory_edits):
            slot_map[slot.name] = slot
            if idx >= 1:
                continue
            n_votes = 2 * len(slot.gate_angles)
            sh = quote_slot_hold(
                slot.model,
                slot.in_cap,
                slot.out_cap,
                n_votes=n_votes,
                vote_model=plan.vote_model,
                vote_in_cap=plan.vote_in_cap,
                vote_out_cap=plan.vote_out_cap,
                renders=4,
            )
            self.ledger.prebook(slot.name, sh.nominal, calls=sh.calls, renders=sh.renders, guarded=sh.guarded)
        return slot_map

    def _fit_target_content(
        self,
        instructions: str,
        user_text: str,
        in_cap: int,
        *,
        model: str = SOL,
        text_schema: dict[str, Any] | None = None,
        use_square_target: bool = False,
    ) -> list[dict[str, Any]] | None:
        t_url = self.judge_target_url if use_square_target else self.target_url
        variants: list[list[dict[str, Any]]] = []
        if self.closeup_url is not None:
            variants.append(
                [
                    {"type": "input_image", "image_url": t_url},
                    {"type": "input_image", "image_url": self.closeup_url},
                    {"type": "input_text", "text": user_text},
                ]
            )
        variants.append(
            [
                {"type": "input_image", "image_url": t_url},
                {"type": "input_text", "text": user_text},
            ]
        )
        if not use_square_target and t_url != self.judge_target_url:
            variants.append(
                [
                    {"type": "input_image", "image_url": self.judge_target_url},
                    {"type": "input_text", "text": user_text},
                ]
            )
        for cand in variants:
            est_tok, wire_b = estimate_input_tokens(instructions, cand, text_schema, model=model)
            if est_tok <= in_cap and wire_b <= MAX_WIRE_BYTES:
                return cand
        return None

    def _run_target_analysis(self, plan: StagePlan) -> TargetBrief:
        try:
            c0 = self._fit_target_content(
                prompts.T0_SYSTEM,
                prompts.T0_USER,
                plan.t0_in_cap,
                text_schema=prompts.t0_schema(),
                use_square_target=True,
            )
            c1 = self._fit_target_content(
                prompts.TR_SYSTEM,
                prompts.TR_USER,
                plan.t0_in_cap,
                text_schema=prompts.tr_schema(),
                use_square_target=True,
            )
            if c0 is None or c1 is None:
                return TargetBrief()

            t_n, t_g = quote_call_pair(plan.t0_model, plan.t0_in_cap, plan.t0_out_cap, is_vote=False)
            if not self.ledger.begin_calls("T0_T1", [(T0_ID, t_n, t_g), (T1_ID, t_n, t_g)]):
                return TargetBrief()

            results = self._execute_parallel_batch(
                [
                    (
                        T0_ID,
                        lambda: self._invoke_single(
                            request_id=T0_ID,
                            model=plan.t0_model,
                            instructions=prompts.T0_SYSTEM,
                            content=c0,
                            effort=plan.t0_effort,
                            max_output_tokens=plan.t0_out_cap,
                            text_schema=prompts.t0_schema(),
                        ),
                    ),
                    (
                        T1_ID,
                        lambda: self._invoke_single(
                            request_id=T1_ID,
                            model=plan.t0_model,
                            instructions=prompts.TR_SYSTEM,
                            content=c1,
                            effort=plan.t0_effort,
                            max_output_tokens=plan.t0_out_cap,
                            text_schema=prompts.tr_schema(),
                        ),
                    ),
                ],
                max_workers=2,
            )
        finally:
            self.ledger.release_slot("T0_T1")

        r0, r1 = results.get(T0_ID), results.get(T1_ID)
        d0: dict[str, Any] = {}
        d1: dict[str, Any] = {}
        if self._is_completed(r0) and getattr(r0, "output_text", None):
            try:
                d0 = json.loads(r0.output_text)
            except ValueError:
                d0 = {}
        if self._is_completed(r1) and getattr(r1, "output_text", None):
            try:
                d1 = json.loads(r1.output_text)
            except ValueError:
                d1 = {}

        t1_keys = {
            text_key(item.get("text", ""))
            for item in (d1.get("texts") or [])
            if isinstance(item, dict) and readable(item.get("text", ""))
        }
        confirmed_texts: list[str] = []
        seen_t: set[str] = set()
        for item in d0.get("texts") or []:
            if not isinstance(item, dict):
                continue
            raw_t = str(item.get("text", "")).strip()
            tk = text_key(raw_t)
            if readable(raw_t) and tk and tk in t1_keys and tk not in seen_t:
                seen_t.add(tk)
                confirmed_texts.append(raw_t[:48])

        c1_map: dict[str, int] = {}
        for item in d1.get("counts") or []:
            if isinstance(item, dict):
                part = " ".join(str(item.get("part", "")).lower().split())
                cnt = item.get("count")
                if part and type(cnt) is int and 1 <= cnt <= 200:
                    c1_map[part] = cnt

        confirmed_counts: list[tuple[str, int]] = []
        seen_p: set[str] = set()
        for item in d0.get("counts") or []:
            if not isinstance(item, dict):
                continue
            part = " ".join(str(item.get("part", "")).lower().split())
            cnt = item.get("count")
            if part and part not in seen_p and type(cnt) is int and c1_map.get(part) == cnt:
                seen_p.add(part)
                confirmed_counts.append((part[:32], cnt))

        view = str(d0.get("view", "unknown"))
        if view not in ("straight", "oblique", "profile", "unknown"):
            view = "unknown"
        support = str(d0.get("support", "unknown"))
        if support not in ("upright", "flat_face_on", "free", "unknown"):
            support = "unknown"
        visible_top = bool(d0.get("visible_top", False))

        return TargetBrief(
            main_object=str(d0.get("main_object", ""))[:64],
            view=view,
            support=support,
            visible_top=visible_top,
            confirmed_texts=tuple(confirmed_texts[:6]),
            confirmed_counts=tuple(confirmed_counts[:5]),
        )

    def _build_candidate(
        self,
        name: str,
        raw_js: str,
        *,
        slot: str,
        fill: float,
        dyaw: int,
        pitch: int | None,
        prewrapped_source: str | None = None,
    ) -> tuple[Candidate | None, str]:
        norm_in = (raw_js or "").replace("\r\n", "\n").replace("\r", "\n")
        cleaned = fix_module(fix_unary_pow(norm_in))
        if not cleaned.strip() or not _EXPORT.search(cleaned):
            return None, "NO_EXPORT_DEFAULT_FUNCTION"
        bad_member = _unsupported_three_member(cleaned)
        if bad_member:
            return None, f"UNKNOWN_THREE_API:THREE.{bad_member}"
        if _flagged(cleaned):
            return None, "NON_UNIFORM_WHOLE_OBJECT_SCALE"
        twork = texcost.texture_work(cleaned)
        if twork is None or twork.ms >= texcost.LIMIT_MS:
            return None, f"SPEED_TEXCOST:{getattr(twork, 'ms', 'unknown')}"
        gwork = geocost.geometry_work(cleaned)
        if gwork is not None and gwork.ms >= geocost.LIMIT_MS:
            return None, f"SPEED_GEOCOST:{gwork.ms}"

        sup_mode = self.locked_support_mode if self.locked_support_mode is not None else parse_support_mode(cleaned)
        eff_pitch: int | None = 0 if sup_mode == "upright" else pitch
        wrapped = prewrapped_source if prewrapped_source is not None else wrap_module(cleaned, fill=fill, outline_fit=True, dyaw=dyaw, pitch=eff_pitch)
        if wrapped is None or _flagged(wrapped):
            return None, "WRAP_FAILED"

        try:
            front = self.renderer.render(wrapped, FRONT_JUDGE, slot=slot)
            sides = self.renderer.render(wrapped, GRID_VIEW, slot=slot)
            shots = judge_shots(front)
        except RenderRejected as rej:
            return None, rej.detail_json
        except ValueError as verr:
            return None, f"INVALID_RENDER_OUTPUT:{verr}"

        cand = Candidate(
            name=name,
            raw=cleaned,
            source=wrapped,
            front=front,
            sides=sides,
            shots=shots,
            dyaw=dyaw,
            pitch=eff_pitch,
            support_mode=sup_mode,
        )
        return cand, ""

    def _ensure_editor_views(self, cand: Candidate, slot: str) -> list[bytes]:
        if cand.views:
            return cand.views
        paint_png: bytes | None = None
        if self.photo_bg is not None and self.renderer.remaining_unreserved() >= 8:
            try:
                paint_opt = replace(FRONT_JUDGE, bg_color=self.photo_bg)
                paint_png = self.renderer.render(cand.source, paint_opt, slot=slot)
            except RenderRejected:
                paint_png = None
        cand.editor_paint = paint_png
        cand.views = zoomed_views(cand.front, paint=paint_png)
        return cand.views

    def _attempt_repair(
        self,
        broken_raw: str,
        error_detail: str,
        plan: StagePlan,
        *,
        dyaw: int,
        pitch: int | None,
        locked_literals: Sequence[str] = (),
        allow_full: bool = False,
        max_changed_lines: int = 160,
    ) -> Candidate | None:
        if not self.repair_available or not broken_raw.strip() or not error_detail.strip():
            return None
        self.repair_available = False
        if "R" not in self.ledger.holds:
            r_hold = quote_slot_hold(plan.repair_model, plan.repair_in_cap, plan.repair_out_cap, renders=4)
            if not self.ledger.admit_slot("R", r_hold.nominal, r_hold.calls, r_hold.renders, guarded=r_hold.guarded):
                return None
        try:
            v_cnt = vertex_count(error_detail)
            if v_cnt > 0:
                user_msg = prompts.vertex_repair(v_cnt, VERTEX_LIMIT, VERTEX_GOAL, broken_raw)
            elif error_detail.startswith("SPEED_TEXCOST"):
                twork = texcost.texture_work(broken_raw)
                loops = [(str(fn)[:48] if fn else None, int(px)) for _, px, _, fn in list(getattr(twork, "loops", ()))[:24]] if twork else []
                user_msg = prompts.speed_repair(loops, broken_raw)
            else:
                trimmed_err = library_lines_removed(error_detail).encode("utf-8")[:1800].decode("utf-8", errors="ignore")
                user_msg = prompts.REPAIR_PATCH.format(errors=trimmed_err, source=broken_raw)

            content = [
                {"type": "input_image", "image_url": self.judge_target_url},
                {"type": "input_text", "text": user_msg},
            ]
            est_tok, wire_b = estimate_input_tokens(
                prompts.EARLY_PATCH_INSTRUCTIONS,
                content,
                model=plan.repair_model,
                js_bytes=len(broken_raw.encode("utf-8")),
            )
            if est_tok > plan.repair_in_cap or wire_b > MAX_WIRE_BYTES:
                return None

            r_n, r_g = quote_call_pair(plan.repair_model, plan.repair_in_cap, plan.repair_out_cap, is_vote=False)
            if not self.ledger.begin_calls("R", [(REPAIR_ID, r_n, r_g)]):
                return None

            resp = self._invoke_single(
                request_id=REPAIR_ID,
                model=plan.repair_model,
                instructions=prompts.EARLY_PATCH_INSTRUCTIONS,
                content=content,
                effort=plan.repair_effort,
                max_output_tokens=plan.repair_out_cap,
            )
            if not self._is_completed(resp) or not getattr(resp, "output_text", None):
                return None

            patched = patch.apply_atomic(
                broken_raw,
                resp.output_text,
                allow_full=allow_full,
                extract_full=extract_source if allow_full else None,
                max_blocks=6,
                max_changed_lines=max_changed_lines,
                max_bullets=6,
                max_bullet_words=100,
                locked_literals=locked_literals,
            )
            if patched.code is None:
                return None
            cand, _ = self._build_candidate("R", patched.code, slot="R", fill=plan.fill, dyaw=dyaw, pitch=pitch)
            return cand
        finally:
            self.ledger.release_slot("R")

    def _lock_explicit_pitch(self, cand: Candidate, plan: StagePlan) -> Candidate:
        if cand.pitch is not None:
            self.pose_locked = True
            return cand
        level_src = wrap_module(cand.raw, fill=plan.fill, outline_fit=True, dyaw=0, pitch=0)
        if level_src is not None and self.renderer.remaining_unreserved() >= 3:
            try:
                size_png = self.renderer.render(level_src, LEAN_SIZE_VIEW)
            except RenderRejected:
                size_png = None
            if size_png is not None:
                measured = lean.measure_box_ratios(size_png)
                if measured is not None:
                    _, _, resolved_pitch = measured
                    locked_cand, _ = self._build_candidate(
                        cand.name,
                        cand.raw,
                        slot="",
                        fill=plan.fill,
                        dyaw=cand.dyaw,
                        pitch=resolved_pitch,
                    )
                    if locked_cand is not None:
                        self.pose_locked = True
                        return locked_cand
        if self.renderer.remaining_unreserved() >= 2:
            zero_cand, _ = self._build_candidate(
                cand.name,
                cand.raw,
                slot="",
                fill=plan.fill,
                dyaw=cand.dyaw,
                pitch=0,
            )
            if zero_cand is not None:
                self.pose_locked = True
                return zero_cand
        self.pose_locked = False
        return cand

    def _run_draft(
        self,
        plan: StagePlan,
        brief: TargetBrief,
        *,
        dyaw: int,
        pitch: int | None,
    ) -> Candidate | None:
        try:
            sys_prompt = prompts.GENERATE_CHAIN_SLANT if self.slanted else prompts.GENERATE_CHAIN
            if brief.support == "flat_face_on" and prompts.FO_OLD in sys_prompt:
                sys_prompt = sys_prompt.replace(prompts.FO_OLD, prompts.FO_NEW, 1)
            sys_prompt = sys_prompt + prompts.FAC_DOC + "\n\n" + prompts.API_GUARD

            user_text = prompts.TARGET_PROPORTIONS + brief.format_for_draft() + "\n\n" + prompts.DRAFT_GUARD
            retry_user_text = prompts.TARGET_PROPORTIONS + brief.format_for_draft() + "\n\n" + prompts.RETRY_DRAFT_GUARD

            cand: Candidate | None = None
            err = ""
            raw_js: str | None = None

            try:
                content = self._fit_target_content(sys_prompt, user_text, plan.draft.in_cap, model=plan.draft.model)
                if content is not None:
                    d_n, d_g = quote_call_pair(plan.draft.model, plan.draft.in_cap, plan.draft.out_cap, is_vote=False)
                    if self.ledger.begin_calls("D", [(plan.draft.base_id, d_n, d_g)]):
                        resp = self._invoke_single(
                            request_id=plan.draft.base_id,
                            model=plan.draft.model,
                            instructions=sys_prompt,
                            content=content,
                            effort=plan.draft.effort,
                            max_output_tokens=plan.draft.out_cap,
                        )
                        d_charged = self.ledger.settled_keys.get(plan.draft.base_id, d_n)
                        self.draft_saved_nominal = max(0, d_n - d_charged)
                        if self._is_completed(resp) and getattr(resp, "output_text", None):
                            raw_js = extract_source(resp.output_text)
                        if raw_js is not None:
                            cand, err = self._build_candidate("D", raw_js, slot="D", fill=plan.fill, dyaw=dyaw, pitch=pitch)
            finally:
                self.ledger.release_slot("D")

            if cand is None:
                self.draft_saved_nominal = 0
                rev_spec = plan.review
                had_c = rev_spec is not None and rev_spec.name in self.ledger.holds
                if had_c and rev_spec is not None:
                    self.ledger.release_slot(rev_spec.name)

                u1_slot = plan.mandatory_edits[0] if plan.mandatory_edits else None
                had_u1 = u1_slot is not None and u1_slot.name in self.ledger.holds
                if had_u1 and u1_slot is not None:
                    self.ledger.release_slot(u1_slot.name)

                if raw_js is not None and err:
                    cand = self._attempt_repair(
                        raw_js,
                        err,
                        plan,
                        dyaw=dyaw,
                        pitch=pitch,
                        allow_full=False,
                        max_changed_lines=160,
                    )

                self.repair_available = False
                self.ledger.release_slot("R")

                if cand is None:
                    rd_id = plan.draft.base_id + REDRAFT_OFFSET
                    rd_hold = quote_slot_hold(
                        plan.draft.retry_model,
                        plan.draft.retry_in_cap,
                        plan.draft.retry_out_cap,
                        renders=4,
                    )
                    if self.ledger.admit_slot(
                        "D_retry",
                        rd_hold.nominal,
                        rd_hold.calls,
                        rd_hold.renders,
                        guarded=rd_hold.guarded,
                    ):
                        try:
                            rd_content = self._fit_target_content(
                                sys_prompt,
                                retry_user_text,
                                plan.draft.retry_in_cap,
                                model=plan.draft.retry_model,
                                use_square_target=True,
                            )
                            rd_n, rd_g = quote_call_pair(
                                plan.draft.retry_model,
                                plan.draft.retry_in_cap,
                                plan.draft.retry_out_cap,
                                is_vote=False,
                            )
                            if rd_content is not None and self.ledger.begin_calls("D_retry", [(rd_id, rd_n, rd_g)]):
                                resp2 = self._invoke_single(
                                    request_id=rd_id,
                                    model=plan.draft.retry_model,
                                    instructions=sys_prompt,
                                    content=rd_content,
                                    effort=plan.draft.retry_effort,
                                    max_output_tokens=plan.draft.retry_out_cap,
                                )
                                if self._is_completed(resp2) and getattr(resp2, "output_text", None):
                                    raw_js2 = extract_source(resp2.output_text)
                                    if raw_js2 is not None:
                                        cand, _ = self._build_candidate(
                                            "D2",
                                            raw_js2,
                                            slot="D_retry",
                                            fill=plan.fill,
                                            dyaw=dyaw,
                                            pitch=pitch,
                                        )
                        finally:
                            self.ledger.release_slot("D_retry")

                if cand is not None:
                    if had_u1 and u1_slot is not None:
                        u1_sh = quote_slot_hold(
                            u1_slot.model,
                            u1_slot.in_cap,
                            u1_slot.out_cap,
                            n_votes=2 * len(u1_slot.gate_angles),
                            vote_model=plan.vote_model,
                            vote_in_cap=plan.vote_in_cap,
                            vote_out_cap=plan.vote_out_cap,
                            renders=4,
                        )
                        self.ledger.admit_slot(
                            u1_slot.name,
                            u1_sh.nominal,
                            calls=u1_sh.calls,
                            renders=u1_sh.renders,
                            guarded=u1_sh.guarded,
                        )
                    if had_c and rev_spec is not None:
                        c_n, c_g = quote_call_pair(rev_spec.model, rev_spec.in_cap, rev_spec.out_cap, is_vote=False)
                        self.ledger.admit_slot(rev_spec.name, c_n, calls=1, renders=0, guarded=c_g)

            if cand is not None:
                cand = self._lock_explicit_pitch(cand, plan)
                self._commit_winner(cand)
            return cand
        finally:
            self.repair_available = False
            self.ledger.release_slot("D")
            self.ledger.release_slot("R")

    def _run_review_stage(self, current: Candidate, plan: StagePlan) -> ReviewFinding:
        rev = plan.review
        if rev is None:
            return ReviewFinding(valid=False, dispatched=False, angles=(0, 1), outcome="disabled")
        cached = self.reviews_by_sha.get(current.source_sha256)
        if cached is not None:
            self.ledger.release_slot(rev.name)
            return cached

        c_n, c_g = quote_call_pair(rev.model, rev.in_cap, rev.out_cap, is_vote=False)
        if rev.name not in self.ledger.holds:
            if not self.ledger.admit_slot(rev.name, c_n, calls=1, renders=0, guarded=c_g):
                return ReviewFinding(valid=False, dispatched=False, angles=(0, 1), outcome="denied_budget")

        try:
            if len(current.shots) < 4:
                return ReviewFinding(valid=False, dispatched=False, angles=(0, 1), outcome="missing_shots")
            schema = prompts.review_schema()

            def build_content(grid_bytes: bytes) -> list[dict[str, Any]]:
                return [
                    {"type": "input_image", "image_url": self.judge_target_url},
                    {"type": "input_image", "image_url": png_data_url(current.shots[0])},
                    {"type": "input_image", "image_url": png_data_url(current.shots[1])},
                    {"type": "input_image", "image_url": png_data_url(current.shots[2])},
                    {"type": "input_image", "image_url": png_data_url(current.shots[3])},
                    {"type": "input_image", "image_url": data_url(grid_bytes)},
                    {"type": "input_text", "text": prompts.REVIEW_USER},
                ]

            content = build_content(current.sides)
            est_tok, wire_b = estimate_input_tokens(prompts.REVIEW_SYSTEM, content, schema, model=rev.model)
            if est_tok > rev.in_cap or wire_b > MAX_WIRE_BYTES:
                try:
                    grid_im = Image.open(io.BytesIO(current.sides)).convert("RGB")
                    if max(grid_im.size) > 768:
                        grid_im.thumbnail((768, 768), Image.Resampling.BILINEAR)
                    jbuf = io.BytesIO()
                    grid_im.save(jbuf, "JPEG", quality=85)
                    content = build_content(jbuf.getvalue())
                    est_tok, wire_b = estimate_input_tokens(prompts.REVIEW_SYSTEM, content, schema, model=rev.model)
                except Exception:
                    pass
            if est_tok > rev.in_cap or wire_b > MAX_WIRE_BYTES:
                return ReviewFinding(valid=False, dispatched=False, angles=(0, 1), outcome="skipped_pack")

            if not self.ledger.begin_calls(rev.name, [(rev.base_id, c_n, c_g)]):
                return ReviewFinding(valid=False, dispatched=False, angles=(0, 1), outcome="denied_budget")

            resp = self._invoke_single(
                request_id=rev.base_id,
                model=rev.model,
                instructions=prompts.REVIEW_SYSTEM,
                content=content,
                effort=rev.effort,
                max_output_tokens=rev.out_cap,
                text_schema=schema,
            )
            if not self._is_completed(resp) or not getattr(resp, "output_text", None):
                return ReviewFinding(valid=False, dispatched=True, angles=(0, 1), outcome="incomplete_review")

            try:
                parsed = json.loads(resp.output_text)
            except ValueError:
                return ReviewFinding(valid=False, dispatched=True, angles=(0, 1), outcome="malformed_review")
            if not isinstance(parsed, dict):
                return ReviewFinding(valid=False, dispatched=True, angles=(0, 1), outcome="malformed_review")

            i0 = parsed.get("first")
            i1 = parsed.get("second")
            if type(i0) is not int or type(i1) is not int or i0 not in (0, 1, 2, 3) or i1 not in (0, 1, 2, 3) or i0 == i1:
                return ReviewFinding(valid=False, dispatched=True, angles=(0, 1), outcome="invalid_review_indices")

            pair = (i0, i1) if i0 < i1 else (i1, i0)
            prim = _sanitize_review_text(parsed.get("primary", ""), max_bytes=260)
            sec = _sanitize_review_text(parsed.get("secondary", ""), max_bytes=260)
            if not prim and sec:
                prim, sec = sec, ""
            finding = ReviewFinding(
                valid=True,
                dispatched=True,
                primary=prim,
                secondary=sec,
                angles=pair,
                outcome="review_ok" if prim else "review_clean",
            )
            self.reviews_by_sha[current.source_sha256] = finding
            return finding
        finally:
            self.ledger.release_slot(rev.name)

    def _build_vote_content(self, img_1: bytes, img_2: bytes, desc: str) -> list[dict[str, Any]]:
        return [
            {"type": "input_text", "text": "Reference image (target object):"},
            {"type": "input_image", "image_url": self.judge_target_url},
            {"type": "input_text", "text": "3D model 1:"},
            {"type": "input_image", "image_url": png_data_url(img_1)},
            {"type": "input_text", "text": "3D model 2:"},
            {"type": "input_image", "image_url": png_data_url(img_2)},
            {"type": "input_text", "text": prompts.JUDGE_USER.format(angle_desc=desc)},
        ]

    def _preflight_gate_feasibility(self, sample_shot: bytes, angles: Sequence[int], plan: StagePlan) -> bool:
        schema = prompts.judge_schema()
        for angle_idx in angles:
            desc = selector.S1_ANGLES[angle_idx][3]
            cnt = self._build_vote_content(sample_shot, sample_shot, desc)
            est_tok, wire_b = estimate_input_tokens(prompts.JUDGE_SYSTEM, cnt, schema, model=plan.vote_model)
            if est_tok > plan.vote_in_cap or wire_b > MAX_WIRE_BYTES:
                return False
        return True

    def _dispatch_gate_votes(
        self,
        slot_name: str,
        plan: StagePlan,
        jobs: list[tuple[int, int, bytes, bytes, str]],
    ) -> Mapping[int, str | None]:
        if not jobs:
            return {}
        v_n, v_g = quote_call_pair(plan.vote_model, plan.vote_in_cap, plan.vote_out_cap, is_vote=True)
        prepared: list[tuple[int, list[dict[str, Any]]]] = []
        vote_specs: list[tuple[int, int, int]] = []
        schema = prompts.judge_schema()

        for req_id, _, img_1, img_2, desc in jobs:
            content = self._build_vote_content(img_1, img_2, desc)
            q_tok, wire_b = estimate_input_tokens(prompts.JUDGE_SYSTEM, content, schema, model=plan.vote_model)
            if q_tok > plan.vote_in_cap or wire_b > MAX_WIRE_BYTES:
                return {}
            prepared.append((req_id, content))
            vote_specs.append((req_id, v_n, v_g))

        if not self.ledger.begin_calls(slot_name, vote_specs, secured_gate=True):
            return {}

        tasks: list[tuple[int, Callable[[], Response | None]]] = []
        for req_id, content in prepared:
            tasks.append(
                (
                    req_id,
                    lambda rid=req_id, cnt=content: self._invoke_single(
                        request_id=rid,
                        model=plan.vote_model,
                        instructions=prompts.JUDGE_SYSTEM,
                        content=cnt,
                        effort=plan.vote_effort,
                        max_output_tokens=plan.vote_out_cap,
                        text_schema=schema,
                    ),
                )
            )
        responses = self._execute_parallel_batch(tasks, max_workers=8)
        return {
            rid: (resp.output_text if (self._is_completed(resp) and getattr(resp, "output_text", None)) else None)
            for rid, resp in responses.items()
        }

    def _run_gated_optical_pose(
        self,
        current: Candidate,
        plan: StagePlan,
        stage_index: int,
    ) -> tuple[Candidate, bool]:
        if not self._preflight_gate_feasibility(current.shots[0], (0, 1, 2, 3), plan):
            return current, False
        v_n, v_g = quote_call_pair(plan.vote_model, plan.vote_in_cap, plan.vote_out_cap, is_vote=True)
        if not self.ledger.admit_slot("P", 8 * v_n, calls=8, renders=8, guarded=8 * v_g):
            return current, False
        try:
            front_req = optical_pose.make_request(current.source, optical_pose.VIEWS[:4])
            front_ev = optical_pose.split_sheet(current.front, front_req)
            preview_fn = optical_pose.sdk_preview(self.renderer, RenderOptions)
            opt_res = optical_pose.refine_archw(
                self.image,
                current.source,
                preview_fn,
                support_mode=current.support_mode,
                max_grids=3,
                front=front_ev,
            )
            if (
                opt_res.status != "verified"
                or tuple(opt_res.pose) == tuple(optical_pose.BASE)
                or not opt_res.source
                or opt_res.source == current.source
            ):
                return current, False

            pose_child, _ = self._build_candidate(
                "P",
                current.raw,
                slot="P",
                fill=plan.fill,
                dyaw=current.dyaw,
                pitch=current.pitch,
                prewrapped_source=opt_res.source,
            )
            if pose_child is None:
                return current, False

            t_pair = selector.pick_worst_two_angles(
                self.survivor_penalties_x2,
                default=(0, 1),
                contradictory=self.contradictory_angles,
            )
            spec = selector.GateSpec(
                base_id=plan.pose_base_id,
                angles=(0, 1, 2, 3),
                policy="upgrade",
                target_angles=t_pair,
            )
            prev_pen = dict(self.survivor_penalties_x2)
            evidence = self.selector.evaluate(
                current.shots,
                pose_child.shots,
                spec,
                lambda jobs: self._dispatch_gate_votes("P", plan, jobs),
                prev_penalties=prev_pen,
            )
            p_kept = evidence.kept
            if not p_kept and getattr(plan, "enable_pareto_u_rescue", False):
                n_calls_ok = sum((v.ab is not None) + (v.ba is not None) for v in evidence.votes)
                all_v = len(evidence.votes) == 4 and n_calls_ok >= 7
                by_a = {v.angle_idx: v for v in evidence.votes}
                no_dissent = all(
                    not (v.ab is not None and v.ba is not None and v.ab[0] < v.ab[1] and v.ba[1] < v.ba[0])
                    and not (not v.valid and ((v.ab is not None and v.ab[0] < v.ab[1]) or (v.ba is not None and v.ba[1] < v.ba[0])))
                    for v in evidence.votes
                )
                no_neg = all(v.contradictory or v.z >= 0 for v in evidence.votes)
                targets_ok = all(
                    t in by_a
                    and (
                        (not by_a[t].contradictory and by_a[t].z >= 0)
                        or (not by_a[t].valid and ((by_a[t].ab is not None and by_a[t].ab[0] >= by_a[t].ab[1]) or (by_a[t].ba is not None and by_a[t].ba[1] >= by_a[t].ba[0])))
                    )
                    for t in t_pair
                )
                if all_v and evidence.s1_verdict == "child" and no_dissent and no_neg and targets_ok:
                    p_kept = True

            if p_kept:
                self._commit_winner(pose_child)
                self._record_history(stage_index, "DONE", f"3D optical pose verified by VLM gate: {opt_res.pose[:2]}")
                return pose_child, True
            return current, True
        finally:
            self.ledger.release_slot("P")

    def _run_pose_stage(
        self,
        current: Candidate,
        plan: StagePlan,
        brief: TargetBrief,
        stage_index: int,
    ) -> tuple[Candidate, bool]:
        if not plan.enable_pose_check:
            return current, False
        if getattr(plan, "pose_solver", "") == "gated_opt":
            return self._run_gated_optical_pose(current, plan, stage_index)
        if self.slanted:
            return current, False
        if not self._preflight_gate_feasibility(current.shots[0], (0, 1, 2, 3), plan):
            return current, False

        v_n, v_g = quote_call_pair(plan.vote_model, plan.vote_in_cap, plan.vote_out_cap, is_vote=True)
        if not self.ledger.admit_slot("P", 8 * v_n, calls=8, renders=9, guarded=8 * v_g):
            return current, False

        try:
            level_src = wrap_module(current.raw, fill=plan.fill, outline_fit=True, dyaw=0, pitch=0)
            if level_src is None:
                return current, False
            try:
                size_png = self.renderer.render(level_src, LEAN_SIZE_VIEW, slot="P")
            except RenderRejected:
                return current, False

            measured = lean.measure_box_ratios(size_png)
            if measured is None:
                return current, False
            r, q, def_pitch = measured
            cur_pitch = def_pitch if current.pitch is None else current.pitch
            poses = lean.candidate_poses(
                r=r,
                q=q,
                default_pitch=cur_pitch,
                view=brief.view,
                support=brief.support,
                visible_top=brief.visible_top,
                slanted=self.slanted,
            )
            if not poses:
                return current, False

            def render_preview(dy: int, p: int) -> bytes | None:
                src = wrap_module(current.raw, fill=plan.fill, outline_fit=True, dyaw=dy, pitch=p)
                if src is None:
                    return None
                try:
                    return self.renderer.render(src, LEAN_VIEW, slot="P")
                except RenderRejected:
                    return None

            best_pose = lean.propose_best_pose(
                self.image,
                (current.dyaw, cur_pitch),
                current.front,
                poses[:6],
                render_preview,
            )
            if best_pose is None or best_pose == (current.dyaw, cur_pitch):
                return current, False

            pose_child, _ = self._build_candidate(
                "P",
                current.raw,
                slot="P",
                fill=plan.fill,
                dyaw=best_pose[0],
                pitch=best_pose[1],
            )
            if pose_child is None:
                return current, False

            spec = selector.GateSpec(
                base_id=plan.pose_base_id,
                angles=(0, 1, 2, 3),
                policy="pose",
                target_angles=(2,),
            )
            evidence = self.selector.evaluate(
                current.shots,
                pose_child.shots,
                spec,
                lambda jobs: self._dispatch_gate_votes("P", plan, jobs),
                prev_penalties=self.survivor_penalties_x2,
            )
            self.survivor_penalties_x2 = evidence.survivor_penalties_x2
            self.open_issues = evidence.open_issues
            if evidence.kept:
                self._commit_winner(pose_child)
                self._record_history(stage_index, "DONE", f"pose adjusted to yaw={best_pose[0]} deg, pitch={best_pose[1]} deg")
                return pose_child, True
            return current, True
        finally:
            self.ledger.release_slot("P")

    def _select_pair_angles(self, slot: EditSlot) -> tuple[int, int]:
        if slot.pair_mode == "lr":
            return (0, 1)
        if slot.pair_mode == "bu":
            return (2, 3)
        return selector.pick_worst_two_angles(self.survivor_penalties_x2, default=(0, 2))

    def _run_edit_slot(
        self,
        current: Candidate,
        slot: EditSlot,
        plan: StagePlan,
        brief: TargetBrief,
        stage_index: int,
        *,
        target_pair: tuple[int, int] | None = None,
        advisory_note: str = "",
    ) -> tuple[Candidate, bool]:
        self.last_slot_outcome = ""
        if slot.name not in self.ledger.holds:
            n_votes = 2 * len(slot.gate_angles)
            sh = quote_slot_hold(
                slot.model,
                slot.in_cap,
                slot.out_cap,
                n_votes=n_votes,
                vote_model=plan.vote_model,
                vote_in_cap=plan.vote_in_cap,
                vote_out_cap=plan.vote_out_cap,
                renders=4,
            )
            if not self.ledger.admit_slot(slot.name, sh.nominal, calls=sh.calls, renders=sh.renders, guarded=sh.guarded):
                self.last_slot_outcome = "denied_budget"
                return current, False

        try:
            if not self._preflight_gate_feasibility(current.shots[0], slot.gate_angles, plan):
                self.last_slot_outcome = "skipped_gate_preflight"
                return current, False

            if target_pair is not None and len(target_pair) == 2 and target_pair[0] != target_pair[1] and all(x in (0, 1, 2, 3) for x in target_pair):
                a0, a1 = (target_pair[0], target_pair[1]) if target_pair[0] < target_pair[1] else (target_pair[1], target_pair[0])
            else:
                a0, a1 = self._select_pair_angles(slot)

            views = self._ensure_editor_views(current, slot=slot.name)
            sighted_mode = bool(getattr(plan, "enable_sighted_cascade", False))
            eff_max_blocks = slot.max_blocks if slot.max_blocks > 0 else 24
            eff_max_lines = slot.max_changed_lines if slot.max_changed_lines > 0 else 0
            allow_full_fallback = bool(getattr(slot, "allow_full", False))

            if sighted_mode and slot.policy == "upgrade":
                instructions, user_tpl = prompts.sighted_skip_prompts(eff_max_blocks)
                max_bul, max_words = 3, 120
            elif slot.policy == "upgrade":
                instructions, user_tpl = prompts.upgrade_prompts(eff_max_blocks, eff_max_lines or 600)
                max_bul, max_words = 3, 80
            elif slot.policy == "astra":
                instructions, user_tpl = prompts.surgical_prompts(eff_max_blocks, eff_max_lines or 160)
                max_bul, max_words = 2, 50
            else:
                instructions, user_tpl = prompts.EARLY_PATCH_INSTRUCTIONS, prompts.EARLY_PATCH_USER
                max_bul, max_words = 3, 80

            clean_adv = _sanitize_review_text(advisory_note, max_bytes=420)
            adv_suffix = f"\nObservation on current renders to verify against TARGET: {clean_adv}" if clean_adv else ""
            cv_suffix = (
                measure_own.diagnose_render(self.photo_ref, current.front, tilted=bool(current.pitch))
                if sighted_mode
                else ""
            )
            phase_goal_full = slot.goal + adv_suffix + cv_suffix

            locked_texts = self._active_locked_texts(brief, current.raw)
            bound_issues = self.open_issues if self.open_issues_sha == current.source_sha256 else ()
            prot_mem = patch.build_protected_memory_prefix(
                locked_texts=locked_texts,
                locked_counts=brief.count_labels(),
                open_issues=bound_issues,
            )
            history = [*self.done_entries, *self.avoid_entries]

            if sighted_mode and slot.in_cap >= 35_000:
                all_pairs = [side_by_side(self.photo_sq, views[idx_v]) for idx_v in range(4)]
                all_lbls = [selector.S1_ANGLES[idx_v][2] for idx_v in range(4)]
                lbl_0, lbl_1 = selector.S1_ANGLES[a0][2], selector.S1_ANGLES[a1][2]
                view_desc = (
                    f"all four side-by-side comparisons (`{all_lbls[0]}`, `{all_lbls[1]}`, `{all_lbls[2]}`, `{all_lbls[3]}`; "
                    f"priority focus `{lbl_0}` & `{lbl_1}`) + 360-degree `#808080` gray grid"
                )
                core_images = [
                    ("TARGET reference photo:", self.judge_target_url),
                    (f"`{all_lbls[0]}` comparison (TARGET left | current module right):", data_url(all_pairs[0])),
                    (f"`{all_lbls[1]}` comparison (TARGET left | current module right):", data_url(all_pairs[1])),
                    (f"`{all_lbls[2]}` comparison (TARGET left | current module right):", data_url(all_pairs[2])),
                    (f"`{all_lbls[3]}` comparison (TARGET left | current module right):", data_url(all_pairs[3])),
                    ("Current 360-degree #808080 gray grid:", data_url(current.sides)),
                ]
                opt_closeup = ("TARGET close-up crop:", self.closeup_url) if self.closeup_url is not None else None
                opt_sheet = None
                resizer_fn = lambda h: tuple(
                    data_url(side_by_side(self.photo_sq, views[idx_v], target_height=h)) for idx_v in range(4)
                )
            else:
                pair_0 = side_by_side(self.photo_sq, views[a0])
                pair_1 = side_by_side(self.photo_sq, views[a1])
                lbl_0 = selector.S1_ANGLES[a0][2]
                lbl_1 = selector.S1_ANGLES[a1][2]
                view_desc = f"`{lbl_0}` and `{lbl_1}` side-by-side pairs + 360-degree `#808080` gray grid"
                core_images = [
                    ("TARGET reference photo:", self.judge_target_url),
                    (f"`{lbl_0}` comparison (TARGET left | current module right):", data_url(pair_0)),
                    (f"`{lbl_1}` comparison (TARGET left | current module right):", data_url(pair_1)),
                    ("Current 360-degree #808080 gray grid:", data_url(current.sides)),
                ]
                opt_closeup = ("TARGET close-up crop:", self.closeup_url) if self.closeup_url is not None else None
                opt_sheet = (
                    "Current 2x2 front overview (front_left, front_right, front_below, front_above):",
                    data_url(view_sheet(views)),
                )
                resizer_fn = lambda h: (
                    data_url(side_by_side(self.photo_sq, views[a0], target_height=h)),
                    data_url(side_by_side(self.photo_sq, views[a1], target_height=h)),
                )

            def try_pack(p_goal: str, hist: Sequence[patch.HistoryEntry]) -> patch.PackedEditPrompt | None:
                return patch.pack_edit_prompt(
                    raw_source=current.raw,
                    instructions=instructions,
                    user_template=user_tpl,
                    view_desc=view_desc,
                    phase_goal=p_goal,
                    protected_memory_prefix=prot_mem,
                    history_entries=hist,
                    core_images=core_images,
                    optional_closeup=opt_closeup,
                    optional_sheet=opt_sheet,
                    in_cap=slot.in_cap,
                    max_wire_bytes=MAX_WIRE_BYTES,
                    target_builder="",
                    locked_literals=locked_texts,
                    pair_resizer_fn=resizer_fn,
                    estimator_fn=lambda ins, cnt, jb: estimate_input_tokens(ins, cnt, model=slot.model, js_bytes=jb),
                )

            packed = try_pack(phase_goal_full, history)
            if packed is None and (adv_suffix or history):
                packed = try_pack(slot.goal, ())
            if packed is None:
                self.last_slot_outcome = "skipped_pack"
                return current, False
            if getattr(plan, "enable_native_overview", False):
                packed = native_overview.upgrade(
                    _sys.modules[__name__],
                    packed,
                    slot,
                    (a0, a1),
                    current.front,
                    current.editor_paint,
                )

            ed_n, ed_g = quote_call_pair(slot.model, slot.in_cap, slot.out_cap, is_vote=False)
            if not self.ledger.begin_calls(slot.name, [(slot.base_id, ed_n, ed_g)]):
                self.last_slot_outcome = "denied_budget"
                return current, False

            self.last_slot_outcome = "dispatched"
            resp = self._invoke_single(
                request_id=slot.base_id,
                model=slot.model,
                instructions=packed.instructions,
                content=packed.content,
                effort=slot.effort,
                max_output_tokens=slot.out_cap,
            )
            if not self._is_completed(resp) or not getattr(resp, "output_text", None):
                self.last_slot_outcome = "incomplete_call"
                return current, True

            if packed.excluded_spans:
                self.last_slot_outcome = "skipped_truncated_source"
                return current, False

            applied = patch.apply_atomic(
                current.raw,
                resp.output_text,
                allow_full=allow_full_fallback,
                extract_full=extract_source if allow_full_fallback else None,
                max_blocks=eff_max_blocks,
                max_changed_lines=eff_max_lines,
                max_bullets=max_bul,
                max_bullet_words=max_words,
                locked_literals=locked_texts,
                seen_digests=self.seen_raw_digests,
                expected_parent_digest=current.raw_sha256,
                excluded_spans=packed.excluded_spans,
            )
            if applied.no_change:
                self.last_slot_outcome = "no_change"
                if clean_adv:
                    self._record_history(stage_index, "AVOID", f"{slot.name} abstained on review note")
                return current, True
            if applied.code is None:
                self.last_slot_outcome = "invalid_patch"
                if applied.reject_reason:
                    self._record_history(stage_index, "AVOID", f"{slot.name} edit rejected ({applied.reject_reason})")
                return current, True

            child, build_err = self._build_candidate(
                slot.name,
                applied.code,
                slot=slot.name,
                fill=plan.fill,
                dyaw=current.dyaw,
                pitch=current.pitch,
            )
            if child is None:
                self.last_slot_outcome = "invalid_build"
                self._record_history(stage_index, "AVOID", f"{slot.name} build failed ({build_err[:64]})")
                return current, True

            post_changed = patch.count_changed_lines(current.raw, child.raw)
            ok_lock, _ = patch.verify_locked_literals(current.raw, child.raw, locked_texts)
            if (
                post_changed == 0
                or (eff_max_lines > 0 and post_changed > eff_max_lines)
                or not ok_lock
                or child.raw_sha256 in self.seen_raw_digests
            ):
                self.last_slot_outcome = "post_filter_rejected"
                return current, True

            self.seen_raw_digests.add(child.raw_sha256)

            spec = selector.GateSpec(
                base_id=slot.base_id,
                angles=slot.gate_angles,
                policy=slot.policy,
                target_angles=(a0, a1),
            )
            prev_u_pen = dict(self.survivor_penalties_x2)
            evidence = self.selector.evaluate(
                current.shots,
                child.shots,
                spec,
                lambda jobs: self._dispatch_gate_votes(slot.name, plan, jobs),
                verified_count_fix=False,
                prev_penalties=prev_u_pen,
            )
            self.contradictory_angles = frozenset(v.angle_idx for v in evidence.votes if v.contradictory)
            u_kept = evidence.kept
            if not u_kept and getattr(plan, "enable_pareto_u_rescue", False) and slot.policy == "upgrade":
                n_calls_ok = sum((v.ab is not None) + (v.ba is not None) for v in evidence.votes)
                all_v = len(evidence.votes) == 4 and n_calls_ok >= 7
                by_a = {v.angle_idx: v for v in evidence.votes}
                no_dissent = all(
                    not (v.ab is not None and v.ba is not None and v.ab[0] < v.ab[1] and v.ba[1] < v.ba[0])
                    and not (not v.valid and ((v.ab is not None and v.ab[0] < v.ab[1]) or (v.ba is not None and v.ba[1] < v.ba[0])))
                    for v in evidence.votes
                )
                no_neg = all(v.contradictory or v.z >= 0 for v in evidence.votes)
                targets_ok = all(
                    t in by_a
                    and (
                        (not by_a[t].contradictory and by_a[t].z >= 0)
                        or (not by_a[t].valid and ((by_a[t].ab is not None and by_a[t].ab[0] >= by_a[t].ab[1]) or (by_a[t].ba is not None and by_a[t].ba[1] >= by_a[t].ba[0])))
                    )
                    for t in (a0, a1)
                )
                if all_v and evidence.s1_verdict == "child" and no_dissent and no_neg and targets_ok:
                    u_kept = True
            if u_kept and not evidence.kept:
                pens_u, iss_u = selector.survivor_penalties_and_issues(evidence.votes, True, prev_u_pen)
                self.survivor_penalties_x2 = dict(pens_u)
                self.open_issues = iss_u
            else:
                self.survivor_penalties_x2 = evidence.survivor_penalties_x2
                self.open_issues = evidence.open_issues
            self.open_issues_sha = child.source_sha256 if u_kept else current.source_sha256

            diff_summary = patch.summarize_diff(current.raw, child.raw)
            if u_kept:
                self.last_slot_outcome = "gate_accepted"
                self._commit_winner(child)
                self._record_history(stage_index, "DONE", f"{slot.name}: {diff_summary}")
                return child, True

            self.last_slot_outcome = "gate_rejected"
            self._record_history(stage_index, "AVOID", f"{slot.name}: {diff_summary} -> {evidence.decision_reason}")
            return current, True
        finally:
            self.ledger.release_slot(slot.name)

    def _admit_and_run_optional(
        self,
        current: Candidate,
        candidates: Sequence[EditSlot],
        plan: StagePlan,
        brief: TargetBrief,
        stage_index: int,
        *,
        target_pair: tuple[int, int],
        advisory_note: str,
        previous_outcome: str = "",
    ) -> tuple[Candidate, bool]:
        for idx, base_slot in enumerate(candidates):
            opt_slot = (
                last_length.for_final(
                    plan,
                    self.ledger,
                    base_slot,
                    previous_outcome,
                    quote_slot_hold,
                    last_edit=(idx == 0),
                )
                if getattr(plan, "enable_last_length", False)
                else base_slot
            )
            n_votes = 2 * len(opt_slot.gate_angles)
            sh = quote_slot_hold(
                opt_slot.model,
                opt_slot.in_cap,
                opt_slot.out_cap,
                n_votes=n_votes,
                vote_model=plan.vote_model,
                vote_in_cap=plan.vote_in_cap,
                vote_out_cap=plan.vote_out_cap,
                renders=4,
            )
            if self.ledger.admit_slot(
                opt_slot.name,
                sh.nominal,
                calls=sh.calls,
                renders=sh.renders,
                guarded=sh.guarded,
            ):
                return self._run_edit_slot(
                    current,
                    opt_slot,
                    plan,
                    brief,
                    stage_index,
                    target_pair=target_pair,
                    advisory_note=advisory_note,
                )
        self.last_slot_outcome = "denied_budget"
        return current, False

    def _waves_feasible(self, plan: StagePlan, waves: Sequence[tuple[EditSlot, int]]) -> bool:
        if (
            self.ledger.faulted
            or self.ledger.guard_breached
            or self.ledger.in_flight_calls > 0
            or bool(self.ledger.unknown_keys)
            or bool(self.ledger.holds)
        ):
            return False
        bill = 0
        calls = 0
        renders = 0
        for sl, cap in waves:
            if cap <= 0:
                return False
            sh = quote_slot_hold(
                sl.model,
                sl.in_cap,
                cap,
                n_votes=2 * len(sl.gate_angles),
                vote_model=plan.vote_model,
                vote_in_cap=plan.vote_in_cap,
                vote_out_cap=plan.vote_out_cap,
                renders=5,
            )
            if not self.ledger.can_admit(
                bill + sh.nominal,
                calls + sh.calls,
                renders + sh.renders + 4,
                guarded=bill + sh.guarded,
            ):
                return False
            bill += sh.nominal
            calls += sh.calls
            renders += sh.renders
        return True

    @staticmethod
    def _highest_cap(pred: Callable[[int], bool], upper: int) -> int:
        lo, hi = 0, int(upper) + 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if pred(mid):
                lo = mid
            else:
                hi = mid
        return lo

    def _run_sighted_cascade(
        self,
        current: Candidate,
        plan: StagePlan,
        brief: TargetBrief,
        rev: ReviewFinding,
    ) -> tuple[Candidate, int]:
        self.ledger.release_all_holds()
        last_pair: tuple[int, int] = rev.angles if rev.valid else (0, 1)
        stage_idx = 1

        def bound_review_hint(stage_pos: int) -> str:
            bound_rev = self.reviews_by_sha.get(current.source_sha256)
            if bound_rev is None or not bound_rev.valid:
                return ""
            if stage_pos == 1:
                return bound_rev.primary or bound_rev.secondary
            return bound_rev.secondary or bound_rev.primary

        def next_target_pair(stage_pos: int) -> tuple[int, int]:
            nonlocal last_pair
            bound_rev = self.reviews_by_sha.get(current.source_sha256)
            if stage_pos == 1 and bound_rev is not None and bound_rev.valid:
                last_pair = bound_rev.angles
                return last_pair
            alt_def = (2, 3) if last_pair != (2, 3) else (0, 1)
            last_pair = selector.pick_worst_two_angles(
                self.survivor_penalties_x2,
                default=alt_def,
                contradictory=self.contradictory_angles,
                prior_pair=last_pair,
            )
            return last_pair


        for pos, slot in enumerate(plan.mandatory_edits, start=1):
            t_pair = next_target_pair(pos)
            hint = bound_review_hint(pos)
            current, _ = self._run_edit_slot(
                current,
                slot,
                plan,
                brief,
                stage_idx,
                target_pair=t_pair,
                advisory_note=hint,
            )
            stage_idx += 1


        master = plan.master_edit
        ran_master = False
        if master is not None:
            m_cap = self._highest_cap(
                lambda t: self._waves_feasible(plan, ((master, t),)),
                plan.sighted_m_ceiling,
            )
            if m_cap >= plan.sighted_m_floor:
                dyn_master = replace(master, out_cap=m_cap)
                t_pair = next_target_pair(stage_idx)
                hint = bound_review_hint(stage_idx)
                current, _ = self._run_edit_slot(
                    current,
                    dyn_master,
                    plan,
                    brief,
                    stage_idx,
                    target_pair=t_pair,
                    advisory_note=hint,
                )
                stage_idx += 1
                ran_master = True

        if not ran_master and plan.master_fallback_edit is not None:
            fb_slot = plan.master_fallback_edit
            fb_cap = self._highest_cap(
                lambda t: self._waves_feasible(plan, ((fb_slot, t),)),
                fb_slot.out_cap,
            )
            if fb_cap >= 10_000:
                dyn_fb = replace(fb_slot, out_cap=fb_cap)
                t_pair = next_target_pair(stage_idx)
                hint = bound_review_hint(stage_idx)
                current, _ = self._run_edit_slot(
                    current,
                    dyn_fb,
                    plan,
                    brief,
                    stage_idx,
                    target_pair=t_pair,
                    advisory_note=hint,
                )
                stage_idx += 1


        v_n, v_g = quote_call_pair(plan.vote_model, plan.vote_in_cap, plan.vote_out_cap, is_vote=True)
        pose_res_nom = (8 * v_n) if plan.enable_pose_check else 0
        pose_res_grd = (8 * v_g) if plan.enable_pose_check else 0
        pose_res_calls = 8 if plan.enable_pose_check else 0
        pose_res_renders = 8 if plan.enable_pose_check else 0

        for opt_slot in plan.optional_edits:
            max_pen = max(self.survivor_penalties_x2.values(), default=10)
            bound_iss = self.open_issues if self.open_issues_sha == current.source_sha256 else ()
            if self.last_slot_outcome == "no_change" and max_pen <= 4 and not bound_iss:
                break
            if max_pen <= 2 and not bound_iss:
                break

            def s5_affordable(c_out: int) -> bool:
                if c_out <= 0:
                    return False
                sh = quote_slot_hold(
                    opt_slot.model,
                    opt_slot.in_cap,
                    c_out,
                    n_votes=2 * len(opt_slot.gate_angles),
                    vote_model=plan.vote_model,
                    vote_in_cap=plan.vote_in_cap,
                    vote_out_cap=plan.vote_out_cap,
                    renders=5,
                )
                return self.ledger.can_admit(
                    sh.nominal + pose_res_nom,
                    sh.calls + pose_res_calls,
                    sh.renders + pose_res_renders + 2,
                    guarded=max(sh.guarded + pose_res_nom, sh.nominal + pose_res_grd),
                )

            opt_cap = self._highest_cap(s5_affordable, opt_slot.out_cap)
            if opt_cap < 11_000:
                break
            dyn_opt = replace(opt_slot, out_cap=opt_cap)
            t_pair = next_target_pair(stage_idx)
            hint = bound_review_hint(stage_idx)
            current, _ = self._run_edit_slot(
                current,
                dyn_opt,
                plan,
                brief,
                stage_idx,
                target_pair=t_pair,
                advisory_note=hint,
            )
            stage_idx += 1

        return current, stage_idx

    def run_stages(self, plan: StagePlan = ACTIVE_PLAN) -> str | None:
        try:
            slot_map = self._prebook_backbone(plan)
            brief = self._run_target_analysis(plan)

            init_dyaw = 0
            init_pitch: int | None = 0 if brief.support == "flat_face_on" else None

            current = self._run_draft(plan, brief, dyaw=init_dyaw, pitch=init_pitch)
            if current is None:
                self.ledger.release_all_holds()
                self.ledger.verify_clean()
                return fallback_module(self.image)

            self.seen_raw_digests.add(current.raw_sha256)
            self.repair_available = False
            self.ledger.release_slot("R")

            if not self.pose_locked:
                self.ledger.release_all_holds()
                self.ledger.verify_clean()
                if self.committed_winner is None:
                    raise RuntimeError("Missing committed winner snapshot")
                assert_shipped_identity(self.committed_winner, current.source)
                return current.source

            rev = self._run_review_stage(current, plan)
            if getattr(plan, "enable_sighted_cascade", False):
                current, stage_idx = self._run_sighted_cascade(current, plan, brief, rev)
                if plan.enable_pose_check:
                    current, _ = self._run_pose_stage(current, plan, brief, stage_idx)
                self.ledger.release_all_holds()
                self.ledger.verify_clean()
                if self.committed_winner is None:
                    raise RuntimeError("Missing committed winner snapshot")
                shipped = current.source
                assert_shipped_identity(self.committed_winner, shipped)
                return shipped
            u1_pair = rev.angles if rev.valid else (0, 1)
            if rev.valid:
                u1_adv = rev.primary
            else:
                u1_adv = "Perform an independent visual audit across all views against TARGET before editing."

            rescue_options: list[EditSlot] = list(plan.optional_edits[:1])
            if plan.compact_fallback is not None:
                rescue_options.append(plan.compact_fallback)

            stage_idx = 1
            ran_rescue = False
            u1_outcome = "skipped"
            if plan.mandatory_edits:
                u1_slot = slot_map.get(plan.mandatory_edits[0].name, plan.mandatory_edits[0])
                current, _ = self._run_edit_slot(
                    current,
                    u1_slot,
                    plan,
                    brief,
                    stage_idx,
                    target_pair=u1_pair,
                    advisory_note=u1_adv,
                )
                u1_outcome = self.last_slot_outcome
                stage_idx += 1
                if u1_outcome == "denied_budget" and rescue_options:
                    current, _ = self._admit_and_run_optional(
                        current,
                        rescue_options,
                        plan,
                        brief,
                        stage_idx,
                        target_pair=u1_pair,
                        advisory_note=u1_adv,
                    )
                    ran_rescue = True
                    stage_idx += 1

            if not ran_rescue and rescue_options and u1_outcome not in ("denied_budget", "skipped_pack"):
                skip_clean_audit = rev.valid and not rev.primary and not rev.secondary and u1_outcome == "no_change"
                if not skip_clean_audit:
                    has_high_pen = max(self.survivor_penalties_x2.values(), default=0) >= 6
                    should_try_u2 = False
                    u2_adv = ""
                    if u1_outcome == "gate_accepted":
                        if rev.secondary or self.open_issues or has_high_pen:
                            should_try_u2 = True
                            u2_adv = rev.secondary
                    elif u1_outcome == "no_change":
                        if rev.secondary:
                            should_try_u2 = True
                            u2_adv = rev.secondary
                        elif rev.primary:
                            should_try_u2 = True
                            u2_adv = f"Unresolved primary defect: {rev.primary}"
                    elif u1_outcome == "gate_rejected":
                        if rev.secondary:
                            should_try_u2 = True
                            u2_adv = rev.secondary
                        elif self.open_issues or has_high_pen or rev.primary or not rev.valid:
                            should_try_u2 = True
                            u2_adv = (
                                f"Prior primary patch failed gate; try a minimal independent fix: {rev.primary}"
                                if rev.primary
                                else ""
                            )
                    else:
                        u2_adv = rev.primary or rev.secondary
                        if u2_adv or self.open_issues or has_high_pen or not rev.valid:
                            should_try_u2 = True

                    if should_try_u2:
                        u2_default = (2, 3) if u1_pair != (2, 3) else (0, 1)
                        u2_pair = selector.pick_worst_two_angles(
                            self.survivor_penalties_x2,
                            default=u2_default,
                            contradictory=self.contradictory_angles,
                            prior_pair=u1_pair,
                        )
                        current, _ = self._admit_and_run_optional(
                            current,
                            rescue_options,
                            plan,
                            brief,
                            stage_idx,
                            target_pair=u2_pair,
                            advisory_note=u2_adv,
                            previous_outcome=u1_outcome,
                        )
                        stage_idx += 1

            if plan.enable_pose_check:
                current, _ = self._run_pose_stage(current, plan, brief, stage_idx)
        finally:
            self.ledger.release_all_holds()

        self.ledger.verify_clean()
        if self.committed_winner is None:
            raise RuntimeError("Missing committed winner snapshot")
        shipped = current.source
        assert_shipped_identity(self.committed_winner, shipped)
        return shipped


def run(
    image: bytes,
    seed: int,
    calls: ModelCalls,
    renderer: Renderer,
    plan: StagePlan = ACTIVE_PLAN,
) -> str | None:
    pipeline = Pipeline(image, seed, calls, renderer)
    shipped = pipeline.run_stages(plan)
    if shipped and getattr(plan, "enable_optical_pose", False):
        dec = optical_pose.run_last(
            pipeline,
            shipped,
            attempt_limit=getattr(plan, "optical_attempt_limit", 3),
            use_roughness_pass=getattr(plan, "enable_roughness_pass", True),
            pose_solver=getattr(plan, "pose_solver", "archw"),
            support_mode=pipeline.final_support_mode,
            front_judge=FRONT_JUDGE,
            cache_key_fn=PatientRenderer.cache_key,
            stretch_guards=(stretches_whole_object, stretches_by_edits),
        )
        shipped = dec.program
    if shipped and not stretches_whole_object(shipped) and not stretches_by_edits(shipped):
        return shipped
    return fallback_module(image)
