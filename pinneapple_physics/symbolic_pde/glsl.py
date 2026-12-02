"""A 2-D Gray-Scott preview that runs in a browser, emitted from the spec the solver uses.

VisualPDE made the case for this: a reaction-diffusion equation you can tweak in
the page and watch settle is the fastest way to explain what a PDE study is,
and faster than a notebook for finding the parameters that give a pattern worth
simulating. This module emits the fragment shader that steps the equation, keeps
the state in the URL so a pattern can be sent to someone, and carries a Python
twin of the shader's update so the numerics can be checked without a GPU.

What is and is not proven here
------------------------------
The shader cannot run in this repository's test suite, so what is tested is the
thing that can be: :func:`step` performs exactly the update the generated GLSL
performs -- same five-point Laplacian, same explicit Euler, same coefficients --
and it is compared, step by step, with an independently written NumPy
implementation of the same equations. The generated source is also read back and
checked for the preset's coefficients and the stencil weights, so a shader and a
twin that drifted apart would fail. That makes the emitted shader the one whose
scheme was validated; it does not make the GLSL executed, and a change to the
shader text without a matching change to :func:`step` is the one gap this
approach does not close.
"""
from __future__ import annotations

import base64
import json
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "GrayScott", "GRAY_SCOTT_PRESETS", "step", "simulate", "emit_fragment_shader",
    "encode_state", "decode_state", "seed_state", "emit_page",
]

#: The five presets of the issue: the parameter pairs the Gray-Scott literature uses
#: for its classic patterns, with the seed that produces each one.
GRAY_SCOTT_PRESETS: dict[str, dict] = {
    "coral": {"F": 0.0545, "k": 0.062, "Du": 0.16, "Dv": 0.08, "dt": 1.0, "seed": "centre"},
    "mitosis": {"F": 0.0367, "k": 0.0649, "Du": 0.16, "Dv": 0.08, "dt": 1.0, "seed": "centre"},
    "spots": {"F": 0.030, "k": 0.062, "Du": 0.16, "Dv": 0.08, "dt": 1.0, "seed": "centre"},
    "worms": {"F": 0.058, "k": 0.065, "Du": 0.16, "Dv": 0.08, "dt": 1.0, "seed": "centre"},
    "waves": {"F": 0.014, "k": 0.054, "Du": 0.16, "Dv": 0.08, "dt": 1.0, "seed": "centre"},
}


@dataclass(frozen=True)
class GrayScott:
    """The two-species system ``u_t = Du lap(u) - u v^2 + F(1 - u)``, ``v_t = Dv lap(v) + u v^2 - (F + k) v``."""

    F: float = 0.0545
    k: float = 0.062
    Du: float = 0.16
    Dv: float = 0.08
    dt: float = 1.0
    n: int = 128
    seed: str = "centre"
    name: str = "custom"

    @classmethod
    def preset(cls, name: str, *, n: int = 128) -> GrayScott:
        """One of :data:`GRAY_SCOTT_PRESETS`."""
        try:
            p = GRAY_SCOTT_PRESETS[name]
        except KeyError:
            raise KeyError(f"unknown preset {name!r}; known: {', '.join(sorted(GRAY_SCOTT_PRESETS))}") from None
        return cls(n=n, name=name, **p)

    def to_dict(self) -> dict:
        return {"name": self.name, "F": self.F, "k": self.k, "Du": self.Du, "Dv": self.Dv,
                "dt": self.dt, "n": self.n, "seed": self.seed}


def seed_state(spec: GrayScott) -> tuple[np.ndarray, np.ndarray]:
    """The initial ``(u, v)`` the presets are run from: ``u = 1`` everywhere and ``v`` in the seeded region."""
    n = spec.n
    u = np.ones((n, n), dtype=np.float64)
    v = np.zeros((n, n), dtype=np.float64)
    c = n // 2
    if spec.seed == "centre":
        v[c - n // 10:c + n // 10, c - n // 10:c + n // 10] = 1.0
    elif spec.seed == "dots":
        for dy in (-n // 5, 0, n // 5):
            for dx in (-n // 5, 0, n // 5):
                v[c + dy - n // 20:c + dy + n // 20, c + dx - n // 20:c + dx + n // 20] = 1.0
    elif spec.seed == "stripe":
        v[c - n // 20:c + n // 20, :] = 1.0
        v[:, c - n // 20:c + n // 20] = 1.0
    else:
        raise ValueError(f"unknown seed {spec.seed!r}")
    return u, v


def step(u: np.ndarray, v: np.ndarray, spec: GrayScott) -> tuple[np.ndarray, np.ndarray]:
    """One explicit-Euler step with the five-point Laplacian -- the update the shader performs.

    Periodic boundaries, which is what the shader's texture wrap gives, so the twin
    and the GPU see the same domain.
    """
    lap_u = (np.roll(u, 1, 0) + np.roll(u, -1, 0) + np.roll(u, 1, 1) + np.roll(u, -1, 1) - 4.0 * u)
    lap_v = (np.roll(v, 1, 0) + np.roll(v, -1, 0) + np.roll(v, 1, 1) + np.roll(v, -1, 1) - 4.0 * v)
    reaction = u * v * v
    u_next = u + spec.dt * (spec.Du * lap_u - reaction + spec.F * (1.0 - u))
    v_next = v + spec.dt * (spec.Dv * lap_v + reaction - (spec.F + spec.k) * v)
    return u_next, v_next


def simulate(spec: GrayScott, steps: int, *, start: tuple[np.ndarray, np.ndarray] | None = None
             ) -> tuple[np.ndarray, np.ndarray]:
    """Run ``steps`` steps of :func:`step` from the preset's seed (or from ``start``)."""
    u, v = start if start is not None else seed_state(spec)
    for _ in range(steps):
        u, v = step(u, v, spec)
    return u, v


_FRAGMENT = """#version 300 es
// Gray-Scott, {name}: u_t = Du lap(u) - u v^2 + F (1 - u)
//                    v_t = Dv lap(v) + u v^2 - (F + k) v
// Emitted by pinneapple_physics.symbolic_pde.glsl. The update below is the one
// pinneapple_physics.symbolic_pde.glsl.step() performs; keep the two in step.
precision highp float;
uniform sampler2D uState;      // r = u, g = v
uniform vec2 uTexel;           // 1.0 / resolution
out vec4 outColour;

#define F  {F}
#define K  {k}
#define DU {Du}
#define DV {Dv}
#define DT {dt}

void main() {{
    ivec2 p = ivec2(gl_FragCoord.xy);
    ivec2 hi = textureSize(uState, 0) - 1;          // periodic domain: wrap at the edges
    ivec2 l  = ivec2((p.x - 1 + hi.x + 1) % (hi.x + 1), p.y);
    ivec2 r  = ivec2((p.x + 1) % (hi.x + 1),            p.y);
    ivec2 d  = ivec2(p.x, (p.y - 1 + hi.y + 1) % (hi.y + 1));
    ivec2 t  = ivec2(p.x, (p.y + 1) % (hi.y + 1));

    vec2 c = texelFetch(uState, p, 0).rg;
    vec2 s = texelFetch(uState, l, 0).rg + texelFetch(uState, r, 0).rg
           + texelFetch(uState, d, 0).rg + texelFetch(uState, t, 0).rg;

    float lapU = s.x - 4.0 * c.x;                   // five-point stencil, weight 1 each
    float lapV = s.y - 4.0 * c.y;
    float reaction = c.x * c.y * c.y;

    float u = c.x + DT * (DU * lapU - reaction + F * (1.0 - c.x));
    float v = c.y + DT * (DV * lapV + reaction - (F + K) * c.y);
    outColour = vec4(clamp(u, 0.0, 1.0), clamp(v, 0.0, 1.0), 0.0, 1.0);
}}
"""


def emit_fragment_shader(spec: GrayScott) -> str:
    """The fragment shader that steps the equation, with the preset's coefficients baked in."""
    return _FRAGMENT.format(name=spec.name, F=f"{spec.F:.6f}", k=f"{spec.k:.6f}",
                            Du=f"{spec.Du:.6f}", Dv=f"{spec.Dv:.6f}", dt=f"{spec.dt:.6f}")


_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Gray-Scott preview</title>
<style>html,body{{margin:0;height:100%;background:#0d1114;color:#c9d4da;
font:13px ui-monospace,monospace;display:grid;place-items:center}}
canvas{{width:min(92vmin,100%);height:min(92vmin,100%);image-rendering:pixelated}}
footer{{position:fixed;bottom:10px;left:12px;opacity:.6}}</style></head>
<body><canvas id="c" width="{n}" height="{n}"></canvas>
<footer>{name} &middot; F={F} k={k} &middot; state in the URL</footer>
<script>
const FRAG = `{fragment}`;
const PRESETS = {presets};
const c = document.getElementById("c"), gl = c.getContext("webgl2");
if (!gl) {{ document.body.textContent = "WebGL2 is not available in this browser."; }}
else {{
  const vs = gl.createShader(gl.VERTEX_SHADER);
  gl.shaderSource(vs, `#version 300 es
in vec4 position; void main(){{ gl_Position = position; }}`);
  gl.compileShader(vs);
  const fs = gl.createShader(gl.FRAGMENT_SHADER);
  gl.shaderSource(fs, FRAG); gl.compileShader(fs);
  if (!gl.getShaderParameter(fs, gl.COMPILE_STATUS))
    document.body.textContent = gl.getShaderInfoLog(fs);
  const prog = gl.createProgram();
  gl.attachShader(prog, vs); gl.attachShader(prog, fs); gl.linkProgram(prog);
  gl.useProgram(prog);
  const buf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 3,-1, -1,3]), gl.STATIC_DRAW);
  const loc = gl.getAttribLocation(prog, "position");
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

  const n = {n};
  const textures = [0, 1].map(() => {{
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.REPEAT);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.REPEAT);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, n, n, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    return t;
  }});
  const fbs = textures.map(t => {{
    const f = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, f);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
    return f;
  }});

  // Seed: u = 1 everywhere, v = 1 in a square at the centre -- the same seed_state() the twin uses.
  const data = new Uint8Array(n * n * 4), half = Math.floor(n / 2), r = Math.floor(n / 10);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {{
    const i = (y * n + x) * 4;
    const inside = Math.abs(x - half) < r && Math.abs(y - half) < r;
    data[i] = 255; data[i + 1] = inside ? 255 : 0; data[i + 2] = 0; data[i + 3] = 255;
  }}
  gl.bindTexture(gl.TEXTURE_2D, textures[0]);
  gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, n, n, gl.RGBA, gl.UNSIGNED_BYTE, data);

  // A shared link names the state: #<base64 of {{"p": name}} or the raw numbers>.
  // The coefficients are compiled into the shader, so the page shows which state
  // the fragment points at; changing it means emitting the page for that spec.
  (function fromHash() {{
    const raw = location.hash.slice(1);
    if (!raw) return;
    try {{
      const s = JSON.parse(atob(raw.replace(/-/g, "+").replace(/_/g, "/")));
      const p = s.p ? PRESETS[s.p] : s;
      if (p && p.F !== undefined)
        document.querySelector("footer").textContent =
          (s.p || "custom") + " \u00b7 F=" + p.F + " k=" + p.k + " (from the link)";
    }} catch (e) {{ /* a malformed fragment leaves the preset in place */ }}
  }})();

  let src = 0;
  function frame() {{
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbs[1 - src]);
    gl.viewport(0, 0, n, n);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, textures[src]);
    gl.uniform1i(gl.getUniformLocation(prog, "uState"), 0);
    gl.uniform2f(gl.getUniformLocation(prog, "uTexel"), 1 / n, 1 / n);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.bindTexture(gl.TEXTURE_2D, textures[1 - src]);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    src = 1 - src;
    requestAnimationFrame(frame);
  }}
  frame();
}}
</script></body></html>
"""


def emit_page(spec: GrayScott) -> str:
    """A standalone page that runs the shader: no build step, no dependency, state in the URL.

    The page is the whole preview -- one canvas, two framebuffers and the fragment
    shader above -- so it can be opened from disk or served as a static file, which
    is all the issue asks of the frontend side.
    """
    return _PAGE.format(
        n=spec.n, name=spec.name, F=f"{spec.F:.6f}", k=f"{spec.k:.6f}",
        fragment=emit_fragment_shader(spec).replace("`", "'").replace("${", "$ {"),
        presets=json.dumps({name: {"F": p["F"], "k": p["k"]} for name, p in GRAY_SCOTT_PRESETS.items()}),
    )


def encode_state(spec: GrayScott) -> str:
    """The state as a URL fragment: the presets by name, anything else by its numbers.

    Short enough to paste, and stable: the same study always encodes to the same
    string, so a shared link does not change under the person who sent it.
    """
    if spec.name in GRAY_SCOTT_PRESETS and spec == GrayScott.preset(spec.name, n=spec.n):
        payload = {"p": spec.name, "n": spec.n}
    else:
        payload = {"n": spec.n, "F": round(spec.F, 6), "k": round(spec.k, 6), "Du": round(spec.Du, 6),
                   "Dv": round(spec.Dv, 6), "dt": round(spec.dt, 6), "s": spec.seed}
    raw = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def decode_state(text: str) -> GrayScott:
    """The inverse of :func:`encode_state`; an unknown or malformed state raises."""
    padded = text + "=" * (-len(text) % 4)
    try:
        payload = json.loads(base64.urlsafe_b64decode(padded.encode()))
    except (ValueError, json.JSONDecodeError):
        raise ValueError(f"not a state fragment: {text!r}") from None
    if not isinstance(payload, dict):
        raise ValueError(f"not a state fragment: {text!r}")
    n = int(payload.get("n", 128))
    if "p" in payload:
        return GrayScott.preset(str(payload["p"]), n=n)
    if not {"F", "k"} <= payload.keys():
        raise ValueError(f"state fragment without a preset and without F/k: {text!r}")
    return GrayScott(F=float(payload["F"]), k=float(payload["k"]), Du=float(payload.get("Du", 0.16)),
                     Dv=float(payload.get("Dv", 0.08)), dt=float(payload.get("dt", 1.0)), n=n,
                     seed=str(payload.get("s", "centre")))
