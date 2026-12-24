"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const token = document.querySelector('meta[name="studio-token"]').content;
  const STAGE = { s1a: "1차", s1b: "2차 의견", s2: "재심사" };
  const PENCIL = {
    A: "M22 72 C32 50 42 26 51 6 C58 28 68 52 80 71 M33 50 C46 47 60 47 71 49",
    B: "M30 8 C31 28 30 50 29 71 M29 9 C54 3 72 12 66 25 C61 35 46 37 33 38 C58 36 78 45 73 58 C67 72 44 73 29 70",
    C: "M76 19 C64 3 38 5 28 26 C18 50 32 73 53 72 C65 71 74 65 79 56",
  };
  const CATEGORY_KEYS = ["KeyQ", "KeyW", "KeyE", "KeyR", "KeyT", "KeyY", "KeyU", "KeyI", "KeyO", "KeyP"];
  let state = null, items = [], index = 0, choice = null, opinion = -1, busy = false, plan = null;

  const el = (tag, props = {}, ...kids) => {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(props)) {
      if (k === "data") Object.assign(node.dataset, v);
      else if (k.startsWith("aria")) node.setAttribute(k, v);
      else node[k] = v;
    }
    node.append(...kids.filter((x) => x !== null && x !== undefined));
    return node;
  };
  const num = (n) => Number(n).toLocaleString("ko-KR");
  const percent = (v) => `${Math.round(v * 100)}%`;

  let toastTimer = 0;
  function toast(message, bad = false) {
    $("toast").textContent = message;
    $("toast").classList.toggle("bad", bad);
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { $("toast").textContent = ""; }, bad ? 7000 : 2600);
  }

  async function api(path, body) {
    let response;
    try {
      response = await fetch(path, body === undefined ? {} : {
        method: "POST", body: JSON.stringify(body),
        headers: { "Content-Type": "application/json", "X-Studio-Token": token },
      });
    } catch {
      throw new Error("서버에 연결할 수 없습니다. 터미널에서 serve가 실행 중인지 확인해 주세요.");
    }
    const data = await response.json().catch(() => ({ error: "서버 응답을 읽을 수 없습니다" }));
    if (!response.ok) throw new Error(data.error || "요청에 실패했습니다");
    return data;
  }
  const guard = (work) => async (...args) => {
    try { return await work(...args); } catch (error) { toast(error.message, true); return undefined; }
  };

  // --- 검수 ---------------------------------------------------------------------

  const pencil = (grade) => {
    const box = el("span", { className: "pencil" });
    box.innerHTML = `<svg viewBox="0 0 100 78" preserveAspectRatio="none"><path pathLength="100" d="${PENCIL[grade]}"/></svg>`;
    return box;
  };

  const loadQueue = guard(async (keepId) => {
    const data = await api(`/api/queue?mode=${$("mode").value}`);
    items = data.items;
    setCounts(data.counts);
    index = Math.max(0, items.findIndex((x) => x.id === keepId));
    renderStrip();
    show();
  });

  function setCounts(counts) {
    state.counts = counts;
    $("n-review").textContent = counts.review ? num(counts.review) : "";
    const options = $("mode").options;
    const labels = [["검수 대기", counts.review], ["무작위 점검", counts.audit], ["골드셋 만들기", counts.gold_left], ["확정한 사진", counts.human]];
    labels.forEach(([name, n], i) => { options[i].textContent = `${name} ${num(n)}`; });
    $("gold-note").textContent = `골드 라벨 ${num(counts.gold_done)}장 완료, ${num(counts.gold_left)}장 남음. 보정에는 40장 이상 필요합니다.`;
  }

  function renderStrip() {
    $("strip").replaceChildren(...items.map((item, i) => {
      const button = el("button", { type: "button", title: item.path, "aria-label": `${i + 1}번째 사진`, onclick: () => go(i) },
        el("img", { src: `/thumb/${item.id}?s=s`, alt: "", loading: "lazy" }),
        item.cluster_size > 1 ? el("span", { className: "stack", textContent: `${item.cluster_size}장` }) : null);
      if (item.confirmed) { button.classList.add("decided"); button.append(pencil(item.confirmed)); }
      return el("li", {}, button);
    }));
    markCurrent();
  }

  function markCurrent() {
    [...$("strip").querySelectorAll("button")].forEach((b, i) => {
      b.setAttribute("aria-current", String(i === index));
      if (i === index) b.scrollIntoView({ block: "nearest", inline: "nearest" });
    });
  }

  function go(next) {
    if (!items.length) return;
    index = Math.min(items.length - 1, Math.max(0, next));
    markCurrent();
    show();
  }

  function show() {
    const item = items[index];
    document.querySelector(".stage").hidden = document.querySelector(".desk").hidden = !item;
    const empty = $("review-empty");
    if (!item) {
      const messages = {
        review: ["검수할 사진이 없습니다", state.counts.decided ? "폴더 정리에서 결과를 확인해 주세요." : "터미널에서 scan과 label을 먼저 실행해 주세요."],
        audit: ["점검할 사진이 없습니다", "자동 확정된 사진 일부가 무작위로 여기 모입니다."],
        gold: ["라벨을 달 골드 표본이 없습니다", "평가 화면에서 골드 표본을 뽑아 주세요."],
        done: ["아직 확정한 사진이 없습니다", "검수 대기에서 Enter로 확정하면 여기 모입니다."],
      }[$("mode").value];
      empty.replaceChildren(el("strong", { textContent: messages[0] }), messages[1]);
    }
    if (!item) { document.querySelector(".stage").parentElement.append(empty); empty.hidden = false; return; }
    empty.hidden = true;

    $("photo").src = `/thumb/${item.id}`;
    $("photo").alt = item.path;
    $("path").textContent = item.path;
    const focus = { sharp: "선명함", soft: "약간 흐림", blurred: "흔들림 또는 초점 이탈" }[item.blur];
    $("shot").textContent = [...item.shot, ...item.exposure, `${item.width}×${item.height}`, `선명도 ${Math.round(item.sharpness)} (${focus})`].join(", ");
    $("members").replaceChildren(...item.members.map((id) => el("img", { src: `/thumb/${id}?s=s`, alt: "같은 묶음의 컷", onclick: () => zoom(id) })));
    $("cluster-row").hidden = item.cluster_size < 2 || item.blind;
    $("cluster-row").querySelector("span").textContent = `같은 묶음 ${item.cluster_size - 1}장에도 적용`;
    $("cluster").checked = true;
    $("why").textContent = item.blind ? "" : (item.decision?.reasons ?? []).join(", ");
    $("opinions").hidden = item.blind || !item.opinions.length;

    const d = item.decision;
    choice = d ? { category: d.category, folder: d.folder, grade: d.grade } : { category: null, folder: null, grade: null };
    opinion = item.opinions.findIndex((o) => o.category === choice.category && o.folder === choice.folder);
    renderDesk();
    const following = items[index + 1];
    if (following) new Image().src = `/thumb/${following.id}`;
  }

  function renderDesk(animate = false) {
    const item = items[index];
    $("opinion-list").replaceChildren(...item.opinions.map((o, i) => el("button", {
      type: "button", className: "opinion", "aria-pressed": String(i === opinion), onclick: () => pickOpinion(i),
    }, el("strong", { textContent: o.folder === o.category ? o.category : `${o.category}, ${o.folder}` }),
      el("span", { className: "num", textContent: `${o.grade}컷 ${percent(o.confidence)}` }),
      el("span", { className: "why", textContent: `${STAGE[o.stage]} ${state.models[o.model] ?? o.model}: ${o.reason}` }))));
    for (const b of $("grades").children) b.setAttribute("aria-pressed", String(b.dataset.grade === choice.grade));
    $("categories").replaceChildren(...state.taxonomy.map((c, i) => el("button", {
      type: "button", "aria-pressed": String(c.key === choice.category), onclick: () => pickCategory(i),
    }, c.key, CATEGORY_KEYS[i] ? el("kbd", { textContent: CATEGORY_KEYS[i].slice(3) }) : null)));
    const folders = state.taxonomy.find((c) => c.key === choice.category)?.folders ?? [];
    $("folders").closest("fieldset").hidden = folders.length < 2;
    $("folders").replaceChildren(...folders.map((f) => el("button", {
      type: "button", "aria-pressed": String(f === choice.folder), textContent: f, onclick: () => { choice.folder = f; renderDesk(); },
    })));
    $("confirm").disabled = !(choice.category && choice.folder && choice.grade);
    $("mark").replaceChildren(...(choice.grade ? [pencil(choice.grade)] : []));
    $("mark").classList.toggle("draw", animate);
  }

  function pickOpinion(i) {
    const o = items[index].opinions[i];
    if (!o) return;
    opinion = i;
    choice = { category: o.category, folder: o.folder, grade: o.grade };
    renderDesk(true);
  }
  function pickCategory(i) {
    const c = state.taxonomy[i];
    if (!c) return;
    if (choice.category !== c.key) { choice.category = c.key; choice.folder = c.folders[0]; opinion = -1; }
    else if (c.folders.length > 1) choice.folder = c.folders[(c.folders.indexOf(choice.folder) + 1) % c.folders.length];
    renderDesk();
  }
  function pickGrade(grade) { choice.grade = grade; renderDesk(true); }

  const confirm = guard(async () => {
    const item = items[index];
    if (busy || !item || $("confirm").disabled) return;
    busy = true;
    try {
      const data = await api("/api/review", { photo_id: item.id, ...choice, cluster: $("cluster").checked, mode: $("mode").value });
      item.confirmed = choice.grade;
      item.decision = { ...(item.decision ?? {}), ...choice, reasons: ["직접 확정"] };
      setCounts(data.counts);
      renderStrip();
      const left = items.findIndex((x, i) => i > index && !x.confirmed);
      if (left >= 0) go(left);
      else if (items.some((x) => !x.confirmed)) go(items.findIndex((x) => !x.confirmed));
      else await loadQueue();
    } finally { busy = false; }
  });

  const undo = guard(async () => {
    if (busy) return;
    busy = true;
    try {
      const data = await api("/api/undo", {});
      if (!data.undone) { toast("되돌릴 확정이 없습니다"); return; }
      const mode = data.undone.mode;
      if ([...$("mode").options].some((o) => o.value === mode)) $("mode").value = mode;
      await loadQueue(data.undone.photo_id);
      toast("마지막 확정을 되돌렸습니다");
    } finally { busy = false; }
  });

  function zoom(id) { $("zoom").querySelector("img").src = `/original/${id}`; $("zoom").hidden = false; }
  const closeZoom = () => { $("zoom").hidden = true; $("zoom").querySelector("img").removeAttribute("src"); };

  // 한글 입력 상태에서도 동작하도록 글자(e.key)가 아니라 자판 위치(e.code)를 본다
  document.addEventListener("keydown", (e) => {
    if (!$("zoom").hidden) { if (["Escape", "KeyF", "Space"].includes(e.code)) { e.preventDefault(); closeZoom(); } return; }
    if ($("view-review").hidden || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.target.matches("select, input:not([type=checkbox]), textarea") || !items.length && e.code !== "KeyZ") return;
    if (["Enter", "Space"].includes(e.code) && e.target.closest(".top, .strip, input")) return;  // 탭·체크박스의 원래 동작
    const grade = { Digit1: "A", Numpad1: "A", Digit2: "B", Numpad2: "B", Digit3: "C", Numpad3: "C" }[e.code];
    const category = CATEGORY_KEYS.indexOf(e.code);
    const run = grade ? () => pickGrade(grade)
      : e.code === "Space" ? () => items[index].opinions.length && pickOpinion((opinion + 1) % items[index].opinions.length)
      : e.code === "Enter" || e.code === "NumpadEnter" ? confirm
      : e.code === "KeyZ" ? undo
      : e.code === "KeyF" ? () => zoom(items[index].id)
      : e.code === "ArrowRight" || e.code === "ArrowDown" ? () => go(index + 1)
      : e.code === "ArrowLeft" || e.code === "ArrowUp" ? () => go(index - 1)
      : category >= 0 ? () => pickCategory(category) : null;
    if (!run) return;
    e.preventDefault();
    if (!e.repeat || e.code.startsWith("Arrow")) run();
  });

  // --- 폴더 정리 -----------------------------------------------------------------

  function treeView(node, other, top, depth = 0) {
    const known = new Map((other?.children ?? []).map((c) => [c.name, c]));
    const kids = node.children.map((c) => el("li", {}, el("details", { open: depth < 1, className: c.children.length ? "" : "leaf" },
      el("summary", { className: `node${known.has(c.name) ? "" : " new"}` }, el("span", { textContent: c.name }),
        (() => { const bar = el("span", { className: "bar", data: { tip: `${c.name}: ${num(c.total)}장` } }, el("i")); bar.firstChild.style.width = `${Math.max(1, (c.total / top) * 100)}%`; return bar; })(),
        el("span", { className: "num", textContent: num(c.total) })),
      c.children.length ? treeView(c, known.get(c.name), top, depth + 1) : null)));
    if (node.own && !node.name) kids.push(el("li", {}, el("div", { className: "node" }, el("span", { textContent: "폴더 밖에 흩어진 사진" }), el("span"), el("span", { className: "num", textContent: num(node.own) }))));
    return el("ul", { className: "tree" }, ...kids);
  }

  function renderPlan(data) {
    plan = data;
    const verb = data.mode === "move" ? "이동" : "복사";
    const held = Object.entries(data.held).map(([k, v]) => `${k} ${num(v)}장`).join(", ");
    $("plan-line").textContent = data.photos ? `사진 ${num(data.photos)}장과 함께 갈 파일 ${num(data.files - data.photos)}개를 ${verb}합니다` : "옮길 사진이 없습니다";
    $("plan-alerts").replaceChildren(...[...data.blockers, ...data.warnings].map((m) => el("p", { className: "alert", textContent: m })),
      el("p", { className: "note", textContent: [held && `그대로 두는 사진: ${held}.`, data.already && `이미 제자리 ${num(data.already)}장.`, data.renamed && `이름이 겹쳐 번호를 붙이는 사진 ${num(data.renamed)}장.`, "사진을 지우거나 덮어쓰지 않습니다."].filter(Boolean).join(" ") }));
    const top = Math.max(data.before.total, 1);
    $("tree-before").replaceChildren(treeView(data.before, data.before, top));
    $("tree-after").replaceChildren(treeView(data.after, data.before, top));
    renderMoves();
    for (const input of document.querySelectorAll("[data-option]")) {
      const value = state.options[input.dataset.option];
      if (input.type === "checkbox") input.checked = value; else input.value = value;
    }
    const box = $("run-box");
    if (!data.allow_execute) {
      box.replaceChildren(el("p", { textContent: "지금은 미리보기 전용입니다. 실제로 정리하려면 서버를 다음 옵션으로 다시 실행해 주세요." }), el("code", { textContent: "python -m cascade_studio serve --allow-execute" }));
    } else {
      const code = el("input", { type: "text", autocomplete: "off", spellcheck: false, "aria-label": "승인 코드" });
      const button = el("button", { type: "button", className: "primary", textContent: `${num(data.files)}개 파일 ${verb}`, disabled: true });
      const ready = !data.blockers.length && data.photos > 0;
      code.disabled = !ready;
      code.oninput = () => { button.disabled = code.value.trim().toLowerCase() !== data.digest; };
      button.onclick = guard(async () => {
        button.disabled = true;
        button.textContent = `${verb} 중`;
        try {
          const r = await api("/api/execute", { approval: code.value });
          toast(r.stranded.length ? `실패한 묶음의 파일 ${num(r.stranded.length)}개를 거두지 못해 새 위치에 남아 있습니다. 파일을 연 프로그램을 닫고 실행 기록에서 되돌려 주세요` : r.failed.length ? `${num(r.done_photos)}장 ${verb}, ${num(r.failed.length)}장 실패: ${r.failed[0].error}` : `${num(r.done_photos)}장을 ${verb}했습니다`, r.failed.length > 0);
        } finally { await loadPlan(); }
      });
      box.replaceChildren(el("p", {}, "계획을 확인했다면 승인 코드 ", el("code", { textContent: data.digest }), "를 입력해 주세요. 계획이 바뀌면 코드도 바뀝니다."), el("div", { className: "actions" }, code, button));
    }
    $("history").replaceChildren(...(data.manifests.length ? data.manifests.map((m) => {
      const label = m.remaining ? `${num(m.remaining)}개 되돌리기` : "되돌림 완료";
      const button = el("button", { type: "button", textContent: label, disabled: !m.remaining || !data.allow_execute });
      button.onclick = guard(async () => {
        button.disabled = true;
        const r = await api("/api/rollback", { manifest: m.id });
        await loadPlan();
        toast(r.failed.length ? `${num(r.restored)}개를 되돌렸고 ${num(r.failed.length)}개는 실패했습니다: ${r.failed[0].error}` : `${num(r.restored)}개 파일을 되돌렸습니다`, r.failed.length > 0);
      });
      return el("div", { className: "history-row" }, el("span", { textContent: `${m.created_at.replace("T", " ")}, ${num(m.files)}개 파일 ${m.mode === "move" ? "이동" : "복사"}${m.complete ? "" : " (중단됨)"}${m.stranded ? `, 실패한 묶음에서 남은 파일 ${num(m.stranded)}개` : ""}` }), button);
    }) : [el("p", { className: "note", textContent: "아직 실행한 적이 없습니다." })]));
  }

  function renderMoves() {
    const word = $("move-filter").value.trim().toLowerCase();
    const hits = plan.moves.filter((m) => !word || `${m.src} ${m.dst}`.toLowerCase().includes(word));
    $("moves").replaceChildren(...hits.slice(0, 200).map((m) => el("tr", {}, el("td", { textContent: m.src }), el("td", { textContent: m.dst }))));
    const partial = plan.moves_total > plan.moves.length || hits.length > 200;
    const count = word ? `찾은 파일 ${num(hits.length)}개` : `모두 ${num(plan.moves_total)}개`;
    $("moves-note").textContent = partial ? `${count} 중 ${num(Math.min(200, hits.length))}개를 보여 줍니다. 전체 목록은 plan 명령이 저장하는 plan.json에 있습니다.` : count;
  }
  const loadPlan = guard(async () => { state = await api("/api/state"); renderPlan(await api("/api/plan")); });

  // --- 비용, 평가, 내보내기 --------------------------------------------------------

  let simTimer = 0, simRun = 0;
  const simulate = guard(async () => {
    const form = $("sim"), run = ++simRun;
    const q = new URLSearchParams(new FormData(form));
    q.set("batch", form.batch.checked ? "1" : "0");
    for (const input of form.querySelectorAll('input[type="range"]')) input.parentElement.querySelector("output").textContent = percent(input.value);
    const data = await api(`/api/simulate?${q}`);
    if (run === simRun) $("cost-out").innerHTML = data.html;  // 서버가 이스케이프한 HTML
  });
  function setupCost() {
    const form = $("sim"), d = state.defaults;
    for (const name of ["stage1", "second", "stage2", "flagship"]) {
      form[name].replaceChildren(...Object.entries(state.models).map(([id, label]) => el("option", { value: id, textContent: label })));
      form[name].value = state.chosen[name];
    }
    for (const name of ["photos", "dedupe_rate", "escalation_rate"]) form[name].value = d[name];
    $("sim-source").textContent = d.source === "이 라이브러리" ? "처음 값은 이 라이브러리에서 나온 비율입니다." : "처음 값은 일반적인 가정입니다.";
    form.oninput = () => { clearTimeout(simTimer); simTimer = setTimeout(simulate, 120); };
    form.onsubmit = (e) => e.preventDefault();
  }
  const loadEval = async () => {
    try { $("eval-out").innerHTML = (await api("/api/eval")).html; }
    catch (error) { $("eval-out").replaceChildren(el("div", { className: "empty" }, el("strong", { textContent: "아직 평가할 수 없습니다" }), error.message)); }
  };
  $("gold-draw").onclick = guard(async () => {
    const r = await api("/api/gold", { count: 100 });
    setCounts(r.counts);
    toast(r.added ? `${num(r.added)}장을 뽑았습니다. 검수 화면의 골드셋 만들기에서 라벨을 달아 주세요.` : "이미 100장 이상 뽑혀 있습니다");
  });
  $("calibrate").onclick = guard(async () => {
    const r = await api("/api/calibrate", {});
    toast(`골드 ${num(r.n)}장으로 신뢰도를 보정했습니다`);
    await loadEval();
  });
  for (const button of document.querySelectorAll("[data-export]")) button.onclick = guard(async () => {
    button.disabled = true;
    try {
      const r = await api("/api/export", { kind: button.dataset.export, reviewed_only: $("reviewed-only").checked });
      $("export-out").textContent = `저장했습니다: ${r.path}`;
    } finally { button.disabled = false; }
  });

  // --- 공통 ----------------------------------------------------------------------

  function open(view) {
    for (const tab of document.querySelectorAll('[role="tab"]')) {
      const on = tab.dataset.view === view;
      tab.setAttribute("aria-selected", String(on));
      $(`view-${tab.dataset.view}`).hidden = !on;
    }
    history.replaceState(null, "", `#${view}`);
    ({ review: loadQueue, plan: loadPlan, cost: simulate, eval: loadEval }[view] ?? (() => {}))();
  }
  document.querySelector("nav").onclick = (e) => { const tab = e.target.closest("[data-view]"); if (tab) { open(tab.dataset.view); tab.blur(); } };
  $("mode").onchange = () => { loadQueue(); $("mode").blur(); };
  $("grades").onclick = (e) => { const b = e.target.closest("[data-grade]"); if (b) pickGrade(b.dataset.grade); };
  $("confirm").onclick = confirm;
  $("skip").onclick = () => go(index + 1);
  $("undo").onclick = undo;
  $("photo").onclick = () => zoom(items[index].id);
  $("zoom").onclick = closeZoom;
  $("move-filter").oninput = renderMoves;
  for (const input of document.querySelectorAll("[data-option]")) input.onchange = guard(async () => {
    const value = input.type === "checkbox" ? input.checked : input.value;
    const data = await api("/api/options", { [input.dataset.option]: value });
    state.options[input.dataset.option] = value;
    renderPlan(data);
  });
  document.addEventListener("pointermove", (e) => {
    const target = e.target.closest?.("[data-tip]"), tip = $("tip");
    tip.hidden = !target;
    if (!target) return;
    tip.textContent = target.dataset.tip;
    tip.style.left = `${Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8)}px`;
    tip.style.top = `${Math.min(e.clientY + 16, innerHeight - tip.offsetHeight - 8)}px`;
  });
  function theme(dark) {
    document.documentElement.classList.toggle("darkroom", dark);
    $("theme").textContent = dark ? "밝은 화면" : "다크룸";
    try { localStorage.setItem("theme", dark ? "dark" : "light"); } catch { /* 저장 불가 환경 */ }
  }
  $("theme").onclick = () => theme(!document.documentElement.classList.contains("darkroom"));
  try { theme(localStorage.getItem("theme") === "dark"); } catch { theme(false); }

  guard(async () => {
    state = await api("/api/state");
    $("mock-note").hidden = !state.is_mock;
    document.body.classList.toggle("is-mock", state.is_mock);
    setCounts(state.counts);
    setupCost();
    const wanted = location.hash.slice(1);
    open(document.querySelector(`[data-view="${CSS.escape(wanted)}"]`) ? wanted : "review");
  })();
})();
