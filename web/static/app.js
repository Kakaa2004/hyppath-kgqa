const state = { examples: [], current: null, busy: false, threshold: 0.7, queryToken: 0 };

const ACTION_HUMAN = {
  "directed_by+": "查导演", "directed_by-": "查导演作品",
  "written_by+": "查编剧", "written_by-": "查编剧作品",
  "starred_actors+": "查演员", "starred_actors-": "查演员作品",
  "has_genre+": "查类型", "has_genre-": "查该类型影片",
  "in_language+": "查语言", "in_language-": "查该语言影片",
  "release_year+": "查年份", "release_year-": "查该年份影片",
  "has_tags+": "查标签", "has_tags-": "查该标签影片",
  "has_imdb_rating+": "查评分", "has_imdb_rating-": "查该评分影片",
  "has_imdb_votes+": "查 IMDb 票数", "has_imdb_votes-": "查该票数档影片"
};

const $ = (id) => document.getElementById(id);
const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (value, digits = 0) => `${(Number(value) * 100).toFixed(digits)}%`;

function renderExamples() {
  $("example-list").innerHTML = state.examples.map((row, index) => `
    <button class="example ${index === 0 ? "active" : ""}" data-qid="${esc(row.qid)}" type="button">
      <span class="hop-chip">${esc(row.hop)}-hop</span>
      <span class="ex-text">${esc(row.title || row.question)}</span>
      <em class="ex-kind">${esc(row.kind || "")}</em>
    </button>`).join("");
  document.querySelectorAll(".example").forEach((el) => el.addEventListener("click", () => selectExample(el.dataset.qid, true)));
}

function selectExample(qid, run) {
  state.current = state.examples.find((row) => row.qid === qid) || state.examples[0];
  if (!state.current) return;
  $("question").value = state.current.question;
  $("hop-indicator").textContent = `${state.current.hop}-hop · ${state.current.qid}`;
  document.querySelectorAll(".example").forEach((el) => el.classList.toggle("active", el.dataset.qid === state.current.qid));
  if (run) runQuery();
}

function renderLoading() {
  const card = $("result-card");
  card.classList.add("loading");
  $("decision-badge").className = "decision-badge loading";
  $("decision-badge").textContent = "搜索证据中";
  $("answer-heading").textContent = "正在搜索并验证候选路径…";
  $("answer-chips").innerHTML = '<div class="skeleton"></div>';
  $("confidence-ring").style.setProperty("--p", "0");
  $("confidence-value").textContent = "··";
  $("path-flow").innerHTML = '<div class="path-node start" style="flex-basis:138px"><div class="node-cap">正在执行</div><div class="node-val">KG 约束验证</div></div>';
  $("path-caption").textContent = "语义势能展开 → MCTS / GA 候选生成 → 小样本假设重排";
  $("candidate-bars").innerHTML = '<div class="skeleton" style="width:92%;height:19px"></div><div class="skeleton" style="width:72%;height:19px"></div>';
  $("plan-list").innerHTML = '<div class="skeleton" style="width:84%;height:19px"></div>';
  $("plan-foot").textContent = "";
}

function renderPath(record) {
  const steps = record.steps || [];
  const answerCount = (record.answer || []).length;
  let html = `<div class="path-node start"><div class="node-cap">主题实体 · START</div><div class="node-val" title="${esc(record.topic)}">${esc(record.topic)}</div></div>`;
  steps.forEach((step, index) => {
    const last = index === steps.length - 1;
    const action = step.action;
    html += `<div class="path-arrow"><span class="action-code">${esc(action)}</span><span class="arrow-line">──▶</span><span class="action-human">${esc(step.label || ACTION_HUMAN[action] || "")}</span></div>`;
    if (last) {
      html += `<div class="path-node end"><div class="node-cap">已验证答案 · ${answerCount}</div><div class="node-val" title="${esc((record.answer || []).join(", "))}">${esc(answerCount === 1 ? (record.answer || [""])[0] : `${answerCount} 个实体（见答案卡）`)}</div></div>`;
    } else {
      const names = (step.examples || []).join(" · ");
      html += `<div class="path-node mid"><div class="node-cap">中间集合 · ${step.count ?? "—"}</div><div class="node-val" title="${esc((step.examples || []).join(", "))}">${esc(names || `${step.count ?? ""} 个实体`)}</div></div>`;
    }
  });
  $("path-flow").innerHTML = html;
}

function render(record) {
  const card = $("result-card");
  card.classList.remove("loading");
  const abstain = record.decision === "abstain";
  const badge = $("decision-badge");
  badge.className = `decision-badge ${abstain ? "abstain" : "answer"}`;
  badge.textContent = abstain ? "低置信 · 建议拒答" : "证据充分 · 可以回答";
  $("answer-heading").textContent = abstain ? "证据置信不足，建议人工复核或暂缓作答" : `已核验 ${record.answer.length} 个答案实体`;
  $("answer-micro").textContent = abstain ? "TOP CANDIDATE · NOT ENDORSED" : "VERIFIED ANSWER";
  const chips = record.answer.slice(0, 11);
  let answerHTML = chips.map((a) => `<span class="answer-chip ${abstain ? "dim" : ""}">${esc(a)}</span>`).join("");
  if (record.answer.length > 11) answerHTML += `<span class="answer-chip more">＋ ${record.answer.length - 11} 个</span>`;
  $("answer-chips").innerHTML = answerHTML;
  $("confidence-value").textContent = pct(record.confidence);
  $("confidence-ring").style.setProperty("--p", Math.max(0, Math.min(100, record.confidence * 100)));
  $("threshold-note").textContent = pct(record.threshold);
  $("path-formula").textContent = `depth=${record.hop} · ${(record.path || []).length} actions`;
  renderPath(record);
  $("path-caption").textContent = `路径语义：${record.path_text || (record.path || []).join(" → ")}`;
  const candidates = record.candidates || [];
  $("candidate-bars").innerHTML = candidates.slice(0, 3).map((c, index) => `
    <div class="candidate-row">
      <span class="rank-no">0${index + 1}</span>
      <div class="candidate-info"><div class="candidate-top"><span class="candidate-name" title="${esc(c.answers.join(", "))}">${esc(c.answers.slice(0, 3).join(" · "))}${c.answers.length > 3 ? " …" : ""}</span></div><div class="bar-track"><div class="bar-fill" style="width:${Math.max(3, c.score * 100).toFixed(1)}%"></div></div></div>
      <span class="candidate-prob">${pct(c.score, 1)}</span>
    </div>`).join("") || '<div class="plan-foot">暂无候选簇。</div>';
  const plans = record.plans || [];
  $("plan-list").innerHTML = plans.slice(0, 3).map((plan, index) => `<div class="plan-row"><span class="plan-idx">0${index + 1}</span>${plan.map((a, i) => `${i ? '<span class="plan-plus">›</span>' : ""}<span class="plan-action">${esc(a)}</span>`).join("")}</div>`).join("") || '<div class="plan-foot">未解析出合法动作路径；语义搜索仍可独立给出证据。</div>';
  $("plan-foot").textContent = plans.length ? `有效动作路径 ${plans.length} 条 · 提案只作为软先验，最终回答均经 KG 执行验证。` : "大模型未提供有效计划，最终证据由 BGE + 混合搜索独立生成。";
  $("trace-stamp").textContent = `AUDITABLE TRACE · ${record.qid} · ${record.hop}-HOP`;
}

async function runQuery() {
  if (state.busy) return;
  if (!state.current) return;
  state.busy = true;
  const token = ++state.queryToken;
  const button = $("run-button");
  const label = button.querySelector(".run-text");
  button.disabled = true;
  label.textContent = "搜索并核验证据中…";
  renderLoading();
  const started = performance.now();
  try {
    const response = await fetch("/api/query", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ qid: state.current.qid, question: $("question").value }) });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.error || "请求失败");
    const remain = Math.max(0, 980 - (performance.now() - started));
    await new Promise((resolve) => setTimeout(resolve, remain));
    if (token === state.queryToken) render(payload.record);
  } catch (error) {
    $("result-card").classList.remove("loading");
    $("decision-badge").className = "decision-badge abstain";
    $("decision-badge").textContent = "离线回放提示";
    $("answer-heading").textContent = error.message;
    $("answer-chips").innerHTML = "";
  } finally {
    button.disabled = false;
    label.textContent = "运行混合推理";
    state.busy = false;
  }
}

async function boot() {
  try {
    const health = await (await fetch("/api/health")).json();
    $("mode-pill").innerHTML = `<i></i>${esc(health.mode_label || "离线证据回放")}`;
    $("threshold-note").textContent = pct(health.threshold || 0.7);
    const payload = await (await fetch("/api/examples")).json();
    state.examples = payload.examples || [];
    state.threshold = payload.threshold || 0.7;
    const ov = payload.overview || {};
    $("stat-em").textContent = ov.test_em || "—";
    $("stat-ece").textContent = ov.test_ece || "—";
    $("stat-triples").textContent = ov.triples || "133,582";
    $("stat-paths").textContent = ov.paths || "6,174";
    renderExamples();
    $("question").readOnly = true;
    selectExample(state.examples[0]?.qid, true);
  } catch (error) {
    $("mode-pill").innerHTML = "<i></i>后端未连接";
    $("answer-heading").textContent = "无法连接演示后端，请先运行 web/server.py。";
  }
}
$("run-button").addEventListener("click", runQuery);
boot();
