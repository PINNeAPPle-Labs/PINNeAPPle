/* Hull Studio, browser side: the transcript, the run button that appears once the case is complete, and the three
 * panes that show what came back (the 3-D scene, the page, the parecer). The transcript is the session: every request
 * sends the whole conversation, so a reload loses nothing that the person was told.
 */
const state = { messages: [], slots: {}, ready: false, mode: "", job: null };

const $ = (id) => document.getElementById(id);

function turn(role, text) {
  const el = document.createElement("div");
  el.className = `turn ${role}`;
  el.textContent = text;
  $("transcript").appendChild(el);
  $("transcript").scrollTop = $("transcript").scrollHeight;
  return el;
}

function slotLine(slots) {
  const keys = ["L_B", "B_T", "cb", "Fr", "route", "level"];
  const parts = keys.filter((k) => slots[k] !== undefined).map((k) => `${k} ${slots[k]}`);
  return parts.length ? `preenchido: ${parts.join(" · ")}` : "";
}

function chips(items) {
  const box = $("chips");
  box.innerHTML = "";
  items.forEach((text) => {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "chip";
    b.textContent = text;
    box.appendChild(b);
  });
}

async function say(text) {
  state.messages.push({ role: "user", content: text });
  turn("user", text);
  $("msg").value = "";
  const r = await fetch("/v1/chat", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ messages: state.messages }),
  });
  if (!r.ok) {
    turn("assistant", `erro do servidor (${r.status})`);
    return;
  }
  const out = await r.json();
  state.messages.push({ role: "assistant", content: out.reply });
  turn("assistant", out.reply);
  state.slots = out.slots || {};
  state.ready = Boolean(out.ready);
  $("slots").textContent = slotLine(state.slots);
  if (out.ready) {
    const minutes = Object.entries(out.estimate_minutes || {})
      .map(([k, v]) => `${k} ~${v} min`)
      .join(" · ");
    chips([minutes ? `Executar (${minutes})` : "Executar", "corpo duplo", "vof", "Fr 0.3"]);
  }
}

async function execute() {
  if (!state.ready || state.job) return;
  const r = await fetch("/v1/run", {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ slots: state.slots }),
  });
  if (!r.ok) {
    const body = await r.json().catch(() => ({}));
    turn("assistant", `não deu para executar: ${body.detail || r.status}`);
    return;
  }
  const job = await r.json();
  state.job = job.job_id || job.id;
  turn("assistant", "executando… (esta aba mostra o progresso; a execução continua no servidor)");
  poll();
}

async function poll() {
  const r = await fetch(`/api/jobs/${state.job}`);
  if (!r.ok) {
    state.job = null;
    turn("assistant", `o job sumiu do servidor (${r.status})`);
    return;
  }
  const j = await r.json();
  const pct = Math.round((j.progress || 0) * 100);
  $("mode").textContent = `${j.status} ${pct}%`;
  if (j.message) $("mode").title = j.message;
  if (j.status === "failed" || j.status === "cancelled") {
    state.job = null;
    turn("assistant", `a execução parou: ${j.error || j.status}`);
    return;
  }
  if (j.status !== "done") {
    setTimeout(poll, 1500);
    return;
  }
  state.job = null;
  show(j.result || {});
}

function show(res) {
  turn("assistant", res.note || "");
  if (res.scene) {
    $("scene").src = res.scene;
    $("scene").hidden = false;
    $("empty3d").hidden = true;
  }
  if (res.dashboard) {
    $("report").src = res.dashboard;
    $("report").hidden = false;
    $("pane-report").querySelector(".empty").hidden = true;
  }
  if (res.dossier) {
    $("parecer").src = res.dossier;
    $("parecer").hidden = false;
    $("pane-parecer").querySelector(".empty").hidden = true;
  }
  const next = $("next");
  next.hidden = false;
  const rows = (res.steps || [])
    .map((s) => `<tr><td>${s.name}</td><td>${s.text}</td><td>${Math.round(s.seconds || 0)} s</td></tr>`)
    .join("");
  next.innerHTML =
    `<p><b>status:</b> ${res.status || "—"}${res.reason ? ` — ${res.reason}` : ""}</p>` +
    (rows ? `<table class="steps"><tr><th>etapa</th><th>o que fez</th><th>tempo</th></tr>${rows}</table>` : "") +
    `<p class="meta">Próximo passo: fechar a execução de referência (o Rt ainda oscila) antes de cotar um número, ` +
    `e rodar a campanha de corpo duplo que alimenta o surrogate. O relatório detalha o custo de cada um.</p>`;
  document.querySelector('[data-pane="pane-3d"]').click();
}

async function boot() {
  const meta = await (await fetch("/api/meta")).json();
  const badge = $("mode");
  badge.textContent = meta.live ? "executa de verdade" : meta.replay ? "modo replay (execução gravada)" : "sem execução";
  badge.className = `badge ${meta.live ? "live" : meta.replay ? "replay" : "off"}`;
  $("msg").placeholder = "ex.: casco Wigley a Fr 0,27, quero ver a onda";
  chips(["Quero a resistência de um casco Wigley a Fr 0,27, com a onda",
         "Casco L/B 6.5, B/T 3.0, Cb 0.55, Fr 0.25, rota rápida"]);
}

$("say").addEventListener("submit", (e) => {
  e.preventDefault();
  const text = $("msg").value.trim();
  if (!text) return;
  if (/^executar/i.test(text) || /^run/i.test(text)) { execute(); return; }
  say(text);
});
document.querySelectorAll(".tab").forEach((t) =>
  t.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === t));
    document.querySelectorAll(".pane").forEach((p) => p.classList.toggle("active", p.id === t.dataset.pane));
  }),
);
$("chips").addEventListener("click", (e) => {
  const t = e.target;
  if (!t.classList || !t.classList.contains("chip")) return;
  const text = t.textContent;
  if (/^executar/i.test(text)) execute();
  else say(text);                     // the chips are themselves sentences the conversation can read
});

boot();
