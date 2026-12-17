// Bring it back: upload -> /api/restore -> 1 damaged photo, 2 damage found, 3 restored (before/after wipe), versions.
const $ = (id) => document.getElementById(id);
const state = { file: null, result: null, selected: 0, seed: 0, models: [], newPhoto: false, hasMarks: false };
const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function setStatus(text, isError = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", isError);
  $("status").setAttribute("role", isError ? "alert" : "status");
}

async function loadModels() {
  try {
    const res = await fetch("/api/models");
    state.models = await res.json();
  } catch {
    setStatus("The server is not running. Start it with: python app/server.py", true);
    return;
  }
  if (!state.models.length) {
    setStatus("No trained model found. Copy the trained *_G.pt files into the models folder, then restart the server.", true);
  }
  $("model").innerHTML = state.models.map((m) => `<option value="${m.id}">${m.name}</option>`).join("");
  updateModelInfo();
}

function currentModel() {
  return state.models.find((m) => m.id === $("model").value);
}

function updateModelInfo() {
  const m = currentModel();
  $("model-about").textContent = m ? m.about : "";
  $("versions-field").hidden = m ? !m.versions : false;
}

async function loadExamples() {
  try {
    const list = await (await fetch("/api/examples")).json();
    if (!list.length) return;
    const kind = (url) => url.split("/").pop().split("_")[0];          // good_3.jpg -> "good"
    const buttons = (urls, label) => urls
      .map((url, i) => `<button type="button" data-url="${url}" aria-label="${label} ${i + 1}"><img src="${url}" alt=""></button>`)
      .join("");
    const hard = list.filter((u) => kind(u) === "hard"), real = list.filter((u) => kind(u) === "real");
    const good = list.filter((u) => !hard.includes(u) && !real.includes(u));
    $("examples-good").innerHTML = buttons(good, "Example");
    $("examples-hard").innerHTML = buttons(hard, "Harder example");
    $("examples-real").innerHTML = buttons(real, "Real damaged photo");
    $("hard-group").hidden = !hard.length;
    $("real-group").hidden = !real.length;
    if (!hard.length && !real.length) $("good-title").textContent = "Try an example";
    $("examples-block").hidden = false;
  } catch { /* examples are optional */ }
}

function setVersions(n) {
  $("versions").value = n;
  $("versions-out").value = n;
}

function useFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    setStatus("This file is not an image. Choose a JPG or PNG file.", true);
    return;
  }
  state.file = file;
  state.seed = 0;
  state.newPhoto = true;
  setVersions(1);                            // one version first; more on request
  setMarking(false);
  clearMarks();
  run();
}

// ── painting the damage the model missed ──────────────────
const canvas = $("marks");
const ctx = canvas.getContext("2d");
let last = null;

function setMarking(on) {
  $("mark-toggle").setAttribute("aria-pressed", String(on));
  $("input-frame").classList.toggle("marking", on);
  $("brush-field").hidden = !on;
  $("mark-hint").hidden = !on;
  $("restore-marked").hidden = $("clear-marks").hidden = !(on || state.hasMarks);
}

function clearMarks() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  state.hasMarks = false;
  $("restore-marked").disabled = true;
  setMarking($("mark-toggle").getAttribute("aria-pressed") === "true");
}

function canvasPoint(e) {
  const r = canvas.getBoundingClientRect();
  return { x: (e.clientX - r.left) * canvas.width / r.width, y: (e.clientY - r.top) * canvas.height / r.height,
           scale: canvas.width / r.width };
}

function paint(p) {
  ctx.strokeStyle = ctx.fillStyle = "rgb(211, 24, 110)";
  ctx.lineWidth = Number($("brush").value) * p.scale;
  ctx.lineCap = ctx.lineJoin = "round";
  ctx.beginPath();
  ctx.moveTo((last || p).x, (last || p).y);
  ctx.lineTo(p.x, p.y);
  ctx.stroke();
  last = p;
  if (!state.hasMarks) {
    state.hasMarks = true;
    $("restore-marked").disabled = false;
  }
}

canvas.addEventListener("pointerdown", (e) => {
  if (!$("input-frame").classList.contains("marking")) return;
  canvas.setPointerCapture(e.pointerId);
  last = null;
  paint(canvasPoint(e));
});
canvas.addEventListener("pointermove", (e) => { if (last) paint(canvasPoint(e)); });
for (const ev of ["pointerup", "pointercancel"]) canvas.addEventListener(ev, () => { last = null; });

function marksBlob() {
  return state.hasMarks ? new Promise((res) => canvas.toBlob(res, "image/png")) : Promise.resolve(null);
}

async function run() {
  if (!state.file || !currentModel()) return;
  const form = new FormData();
  form.append("image", state.file);
  form.append("model", $("model").value);
  form.append("versions", $("versions").value);
  form.append("seed", state.seed);
  const marks = await marksBlob();
  if (marks) form.append("marks", marks, "marks.png");
  document.body.classList.add("busy");
  $("again").disabled = true;
  setStatus("Restoring…");
  try {
    const res = await fetch("/api/restore", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "The restoration failed.");
    state.result = data;
    state.selected = 0;
    show(data);
    setStatus("");
  } catch (err) {
    setStatus(err.message === "Failed to fetch" ? "The server is not running. Start it with: python app/server.py" : err.message, true);
  } finally {
    document.body.classList.remove("busy");
    $("again").disabled = !(currentModel() && currentModel().versions);
  }
}

function show(data) {
  const ar = data.width / data.height;
  if (state.newPhoto || canvas.width !== data.width || canvas.height !== data.height) {
    canvas.width = data.width;                // painting happens at the photo's own resolution
    canvas.height = data.height;
    state.newPhoto = false;
    clearMarks();
  }
  for (const id of ["input-frame", "found-frame", "compare-frame"]) $(id).style.setProperty("--ar", ar);
  $("input").src = data.input;
  $("found-photo").src = data.input;
  $("overlay").src = data.damage;
  $("before").src = data.input;
  for (const id of ["drop-empty", "found-empty", "result-empty"]) $(id).hidden = true;
  for (const id of ["input-frame", "found-frame", "compare-frame", "damage-row", "tools", "wipe-hint", "versions-panel"]) {
    $(id).hidden = false;
  }
  const pct = Math.round(data.damaged_fraction * 100);
  $("damage-stat").textContent = pct === 0
    ? "The model found no damage. If you can see some, paint over it with Mark damage."
    : `The model found damage on ${pct}% of the photo`;
  const model = state.models.find((m) => m.id === data.model);
  $("timing").textContent = `${model ? model.name : data.model}${data.marked ? ", with your marks" : ""}, ` +
    `${data.seconds.toFixed(2)} s on this computer`;

  const n = data.versions.length;
  const several = Boolean(model && model.versions);
  $("versions-note").textContent = n > 1
    ? "The damage can be rebuilt in more than one way. Pick the version you prefer."
    : several ? "This model can also propose other versions of what was missing."
    : "This model gives one version.";
  $("more-versions").hidden = !(several && n === 1);
  $("versions-panel").classList.toggle("single", n < 2);
  $("again").hidden = !(several && n > 1);
  $("version-list").innerHTML = n < 2 ? "" : data.versions
    .map((src, i) => `<button type="button" role="radio" aria-checked="${i === 0}" data-i="${i}">
        <img src="${src}" alt=""><span>Version ${i + 1}</span></button>`)
    .join("");
  select(0);
  reveal();
}

function select(i) {
  state.selected = i;
  const src = state.result.versions[i];
  $("after").src = src;
  $("download").href = src;
  $("download").download = `restored-version-${i + 1}.jpg`;
  const n = state.result.versions.length;
  $("result-name").textContent = n > 1 ? `Restored, version ${i + 1} of ${n}` : "Restored";
  for (const b of $("version-list").querySelectorAll("button")) {
    b.setAttribute("aria-checked", String(Number(b.dataset.i) === i));
  }
}

function setWipe(pos) {
  $("compare-frame").style.setProperty("--pos", `${pos}%`);
  $("wipe").value = pos;
  $("tag-before").classList.toggle("gone", pos < 15);       // a label only where its photo shows
  $("tag-after").classList.toggle("gone", pos > 85);
}

// the one animated moment: the restored photo sweeps across the damaged one, then fills the frame
function reveal() {
  if (reduceMotion) return setWipe(0);
  const start = performance.now(), dur = 1100;
  const step = (t) => {
    const k = Math.min(1, (t - start) / dur);
    const ease = 1 - Math.pow(1 - k, 3);
    setWipe(100 - 100 * ease);
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

// ── events ─────────────────────────────────────────────
$("model").addEventListener("change", () => { updateModelInfo(); state.seed = 0; run(); });
$("versions").addEventListener("input", () => { $("versions-out").value = $("versions").value; });
$("versions").addEventListener("change", run);
$("settings").addEventListener("submit", (e) => e.preventDefault());
$("again").addEventListener("click", () => { state.seed += 1; run(); });
$("more-versions").addEventListener("click", () => { setVersions(3); run(); });
$("wipe").addEventListener("input", (e) => setWipe(e.target.value));
$("version-list").addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (b) select(Number(b.dataset.i));
});
$("version-list").addEventListener("keydown", (e) => {
  if (!state.result || !["ArrowLeft", "ArrowRight"].includes(e.key)) return;
  const n = state.result.versions.length;
  const i = (state.selected + (e.key === "ArrowRight" ? 1 : n - 1)) % n;
  select(i);
  $("version-list").querySelector(`[data-i="${i}"]`).focus();
});

const drop = $("drop");
const isEmpty = () => !$("drop-empty").hidden;     // the drop area opens the file chooser only while empty
$("choose").addEventListener("click", (e) => { e.stopPropagation(); $("file").click(); });
$("another").addEventListener("click", () => $("file").click());
drop.addEventListener("click", () => { if (isEmpty()) $("file").click(); });
drop.addEventListener("keydown", (e) => {
  if (isEmpty() && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); $("file").click(); }
});
$("mark-toggle").addEventListener("click", () => setMarking($("mark-toggle").getAttribute("aria-pressed") !== "true"));
$("clear-marks").addEventListener("click", clearMarks);
$("restore-marked").addEventListener("click", () => { setMarking(false); run(); });
$("file").addEventListener("change", (e) => { useFile(e.target.files[0]); e.target.value = ""; });
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("dragging"); });
drop.addEventListener("dragleave", () => drop.classList.remove("dragging"));
drop.addEventListener("drop", (e) => {
  e.preventDefault();
  drop.classList.remove("dragging");
  useFile(e.dataTransfer.files[0]);
});
document.addEventListener("paste", (e) => {
  const item = [...e.clipboardData.items].find((it) => it.type.startsWith("image/"));
  if (item) useFile(item.getAsFile());
});
$("examples-block").addEventListener("click", async (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  const blob = await (await fetch(b.dataset.url)).blob();
  useFile(new File([blob], b.dataset.url.split("/").pop(), { type: blob.type }));
});

loadModels();
loadExamples();
