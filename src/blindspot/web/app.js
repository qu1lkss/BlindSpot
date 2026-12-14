const byId = (id) => document.getElementById(id);
const form = byId("upload");
const inputs = [...form.querySelectorAll("input[type=file]")];
const studies = byId("studies");
const detail = byId("detail");
const activity = byId("activity");
const issues = byId("issues");
const agentProfile = byId("agent-profile");
let currentStudy = null;
let uploadKey = null;
const commandKeys = new Map();
let busy = false;
let baselineTimer;
let searchTimer;

function setLimitOptions(select, current) {
  select.replaceChildren(new Option(current == null ? "По регламенту" : "до " + current, ""));
  for (const n of [5, 10, 15, 20]) {
    if (n !== current) select.add(new Option("до " + n, String(n)));
  }
}

function setBusy(value) {
  busy = value;
  byId("back").disabled = value;
  byId("edit").disabled = value;
  byId("start").disabled = value;
  byId("repeat").disabled = value;
  byId("repeat-budget").disabled = value;
  byId("repeat-f2").disabled = value;
  byId("open-source").disabled = value;
  byId("search").disabled = value;
  byId("stop").disabled = value;
  byId("prepare").disabled = value;
  byId("freeze").disabled = value;
  byId("confirm").disabled = value;
  form.querySelector("fieldset").disabled = value;
  byId("refresh").disabled = value;
  byId("new").disabled = value;
  byId("validate").disabled = value;
  for (const button of studies.querySelectorAll("button")) button.disabled = value;
}

function clearErrors() {
  issues.replaceChildren();
  for (const input of inputs) {
    input.removeAttribute("aria-invalid");
    byId(input.name + "-error").textContent = "";
  }
}

function showErrors(errors) {
  for (const { field, message } of errors) {
    const root = field?.split(/[.[]/, 1)[0];
    const input = inputs.find((item) => item.name === root);
    const fieldName = input?.labels[0].textContent;
    const path = fieldName ? fieldName + field.slice(root.length) : field;
    const text = path ? path + " — " + message : message;
    if (!form.hidden && input) {
      input.setAttribute("aria-invalid", "true");
      const hint = byId(input.name + "-error");
      hint.textContent += (hint.textContent ? "\n" : "") + (field === root ? message : text);
    } else {
      const row = document.createElement("li");
      row.textContent = text;
      issues.append(row);
    }
  }
}

function clearSelection() {
  clearTimeout(searchTimer);
  clearTimeout(baselineTimer);
  currentStudy = null;
  uploadKey = null;
  detail.hidden = true;
  byId("repeat").hidden = true;
  byId("repeat-limit").hidden = true;
  byId("conclusion").hidden = true;
  clearErrors();
  activity.textContent = "";
}

function workspace(visible) {
  byId("workspace").hidden = !visible;
  byId("cover").hidden = visible;
  byId("library").hidden = visible;
}

function studyTitle(study) {
  switch (study.stage) {
    case "черновик": return study.validation ? "Ошибки в файлах" : "Проверка файлов";
    case "проверена": return "Файлы проверены";
    case "подготовлена": return "Выборки готовы";
    case "базовый расчёт": return study.baseline?.status === "очередь" ? "Расчёт в очереди" : "Считаем метрики…";
    case "отказ": return "Ошибка расчёта";
    case "остановлена": return "Исследование остановлено";
    case "поиск": {
      const labels = {
        "очередь": "Поиск в очереди", "выполняется": "Идёт поиск на F1…", "ошибка": "Поиск приостановлен",
        "завершена": "Поиск завершён", "остановлена": "Поиск остановлен",
      };
      return labels[study.search_job?.status] || "Поиск на F1";
    }
    case "план зафиксирован": return "План проверки на F2";
    case "подтверждение": return "Проверяем на F2…";
    case "итоги": return study.repeat_of ? "Повторная проверка на F2" : "Независимая проверка на F2";
    default: return "Исследование";
  }
}

function showStudy(study) {
  const previous = currentStudy;
  currentStudy = study;
  const changed = previous?.id !== study.id || previous?.stage !== study.stage;
  if (changed) {
    byId("settings").open = false;
    byId("baseline").open = false;
    byId("repeat-budget").checked = true;
    setLimitOptions(byId("repeat-f2"), study.confirmation_limit);
    if (study.confirmation_limit === 5 && study.agent_model?.max_calls >= 50) {
      byId("repeat-f2").value = "10";
    }
  }
  activity.textContent = "";
  clearErrors();
  const uploaded = !form.hidden && study.stage === "проверена";
  if (uploaded) form.hidden = true;
  showErrors(study.validation?.errors || []);
  detail.hidden = !form.hidden;
  if (!form.hidden) {
    form.querySelector("[aria-invalid=true]")?.focus();
    return;
  }
  byId("workspace-title").textContent = studyTitle(study);
  byId("validate").hidden = study.stage !== "черновик";
  byId("edit").hidden = !uploaded;
  byId("settings").hidden = uploaded;
  byId("prepare").hidden = study.stage !== "проверена";
  byId("repeat").hidden = !study.can_repeat;
  byId("repeat-limit").hidden = !study.can_repeat || study.confirmation_limit == null;
  const offer = study.repeat_budget;
  byId("budget-option").hidden = !offer;
  if (offer) {
    const tokens = offer.max_tokens?.toLocaleString("ru-RU");
    const budget = offer.max_calls + " запросов · до " + offer.money_limit + " ₽";
    byId("budget-label").textContent = tokens && offer.max_calls === study.agent_model?.max_calls
      ? "До " + tokens + " токенов на ответ"
      : budget + (tokens ? " · " + tokens + " токенов на ответ" : "");
  }
  byId("open-source").hidden = !study.repeat_of;
  byId("identity").textContent = study.id + " · ревизия " + study.revision;
  const sizes = study.preparation
    ? "F1 · " + study.preparation.f1_rows + "     F2 · " + study.preparation.f2_rows
    : "";
  byId("split").textContent = study.stage === "подготовлена" ? sizes : "";
  byId("sizes").textContent = study.stage !== "подготовлена" ? sizes : "";
  showBaseline(study, changed);
  showSearch(study, previous);
  showSearchControl(study);
  showConfirmation(study);
}

const metricFormat = new Intl.NumberFormat("ru-RU", { minimumFractionDigits: 4, maximumFractionDigits: 6 });
const pending = new Set(["очередь", "выполняется"]);

function metricValue(measurement) {
  return measurement.value === null ? "Не определено. " + measurement.reason : metricFormat.format(measurement.value);
}

function makeTable(captionText, headers, values) {
  const table = document.createElement("table");
  if (captionText) table.createCaption().textContent = captionText;
  const heading = table.createTHead().insertRow();
  for (const label of headers) {
    const cell = document.createElement("th");
    cell.scope = "col";
    cell.textContent = label;
    heading.append(cell);
  }
  const body = table.createTBody();
  for (const [name, ...numbers] of values) {
    const row = body.insertRow();
    const cell = document.createElement("th");
    cell.scope = "row";
    cell.append(name instanceof Node ? name : String(name));
    row.append(cell);
    for (const number of numbers) {
      const value = row.insertCell();
      value.textContent = number;
    }
  }
  return table;
}

function showMeasurements(measurements) {
  const metrics = byId("metrics");
  metrics.replaceChildren();
  if (!measurements.length) return;
  const quality = [];
  const matrix = new Map();
  const predicted = new Set();
  for (const item of measurements) {
    if (item.metric === "confusion_matrix") {
      if (!matrix.has(item.actual)) matrix.set(item.actual, new Map());
      matrix.get(item.actual).set(item.predicted, metricValue(item));
      predicted.add(item.predicted);
    } else {
      const names = { accuracy: "Доля верных ответов (accuracy)", macro_f1: "Macro-F1" };
      const label = item.metric === "recall" ? "Полнота класса " + JSON.parse(item.actual) : names[item.metric];
      quality.push([label, metricValue(item)]);
    }
  }
  metrics.append(makeTable("Метрики классификации", ["Показатель", "Значение"], quality));
  if (matrix.size) {
    const columns = [...predicted];
    const rows = Array.from(matrix, ([label, cells]) => [
      JSON.parse(label), ...columns.map((col) => cells.get(col) ?? "Нет измерения"),
    ]);
    metrics.append(makeTable("Матрица ошибок, строка — истинный класс, столбец — прогноз",
      ["Истинный класс", ...columns.map((key) => JSON.parse(key))], rows));
  }
}

function showBaseline(study, changed) {
  clearTimeout(baselineTimer);
  const result = study.baseline;
  byId("start").hidden = study.stage !== "подготовлена" || Boolean(result);
  const saved = result?.status === "сохранён";
  byId("baseline").hidden = !saved;
  byId("predictions").hidden = !saved;
  byId("baseline-state").textContent = study.stage === "отказ" ? result?.reason || "" : "";
  if (saved && changed) {
    const accuracy = result.measurements.find(item => item.metric === "accuracy")?.value;
    byId("baseline-title").textContent = "Базовые метрики" + (accuracy == null ? "" : " · Точность " + percent(accuracy) + "%");
    showMeasurements(result.measurements);
    byId("predictions").href = "/studies/" + encodeURIComponent(study.id) + "/predictions";
  }
  if (!pending.has(result?.status)) return;
  const update = async () => {
    try {
      const latest = await readStudy(study.id);
      if (currentStudy !== study) return;
      showStudy(latest);
      if (!pending.has(latest.baseline?.status)) await loadStudies();
    } catch {
      if (currentStudy !== study) return;
      byId("baseline-state").textContent = "Не удалось обновить состояние расчёта. Повторяем запрос…";
      baselineTimer = setTimeout(update, 3000);
    }
  };
  baselineTimer = setTimeout(update, 1000);
}

async function readResponse(response) {
  if (response.ok) return response.json();
  const body = await response.json().catch(() => ({}));
  const error = new Error(body.message || "Не удалось выполнить запрос.");
  error.status = response.status;
  error.field = body.field;
  throw error;
}

async function readStudy(id) {
  const response = await fetch("/studies/" + encodeURIComponent(id), { cache: "no-store" });
  return readResponse(response);
}

async function openStudy(id) {
  setBusy(true);
  clearSelection();
  form.hidden = true;
  workspace(true);
  byId("workspace-title").textContent = "Загрузка…";
  byId("workspace-title").focus();
  try {
    showStudy(await readStudy(id));
    activity.textContent = "";
  } catch (error) {
    byId("workspace-title").textContent = "Не удалось открыть исследование";
    activity.textContent = error.status ? error.message : "";
  } finally {
    setBusy(false);
  }
}

function listEntry(study) {
  const entry = document.createElement("li");
  const summary = document.createElement("div");
  const id = document.createElement("strong");
  id.textContent = (study.repeat_of ? "Повтор " : "") + study.id.slice(0, 8);
  id.title = study.id;
  const meta = document.createElement("span");
  meta.className = "metadata";
  const date = new Date(study.created_at).toLocaleString("ru-RU", { dateStyle: "short", timeStyle: "short" });
  meta.textContent = date + " · " + study.stage;
  summary.append(id, meta);
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = "Открыть";
  button.setAttribute("aria-label", "Открыть исследование " + study.id);
  button.disabled = busy;
  button.addEventListener("click", () => openStudy(study.id));
  entry.append(summary, button);
  return entry;
}

async function loadStudies() {
  const statusLine = byId("status");
  const state = byId("library-state");
  const count = byId("count");
  state.hidden = false;
  state.dataset.state = "loading";
  statusLine.textContent = "Загрузка исследований…";
  try {
    const response = await fetch("/studies", { cache: "no-store" });
    const { items } = await readResponse(response);
    studies.replaceChildren(...items.map(listEntry));
    count.textContent = String(items.length).padStart(2, "0");
    count.hidden = false;
    state.dataset.state = items.length ? "ready" : "empty";
    state.hidden = items.length > 0;
    statusLine.textContent = items.length ? "" : "Сохранённых исследований пока нет.";
  } catch {
    studies.replaceChildren();
    count.hidden = true;
    state.dataset.state = "error";
    statusLine.textContent = "Не удалось загрузить исследования.";
  }
}

async function refreshStudies() {
  setBusy(true);
  try {
    await loadStudies();
  } finally {
    setBusy(false);
  }
}

async function command(path, revision, key, body) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Idempotency-Key": key, "If-Match": String(revision) },
    body,
  });
  return readResponse(response);
}

async function studyCommand(action, body) {
  const { id, revision } = currentStudy;
  const path = "/studies/" + encodeURIComponent(id) + "/" + action;
  const version = path + "/" + revision + (body ? "/" + body.toString() : "");
  if (!commandKeys.has(version)) commandKeys.set(version, crypto.randomUUID());
  const result = await command(path, revision, commandKeys.get(version), body);
  commandKeys.delete(version);
  return result;
}

async function checkMaterials() {
  activity.textContent = "Проверяем файлы…";
  const report = await studyCommand("validate");
  showStudy({ ...report, validation: report });
  if (report.valid) byId("workspace-title").focus();
}

async function submitMaterials(event) {
  event.preventDefault();
  clearErrors();
  const missing = inputs.filter((input) => !input.files.length);
  if (missing.length) {
    showErrors(missing.map((input) => ({ field: input.name, message: "Выберите файл." })));
    activity.textContent = "";
    missing[0].focus();
    return;
  }
  const body = new FormData(form);
  if (!body.get("confirmation_limit")) body.delete("confirmation_limit");
  uploadKey ??= crypto.randomUUID();
  await runCommand(async () => {
    activity.textContent = "Загружаем файлы…";
    const study = await command("/studies", 0, uploadKey, body);
    currentStudy = study;
    await checkMaterials();
  });
}

async function runCommand(action) {
  setBusy(true);
  try {
    await action();
  } catch (error) {
    if (error.status === 409 && currentStudy) {
      const id = currentStudy.id;
      clearSelection();
      form.hidden = true;
      byId("workspace-title").textContent = "Сохранённое исследование";
      try {
        showStudy(await readStudy(id));
        activity.textContent = "Исследование изменилось. Данные обновлены.";
      } catch {
        activity.textContent = "Откройте исследование заново.";
      }
    } else {
      activity.textContent = error.field ? "" : error.status ? error.message : "Ошибка соединения. Повторите команду.";
      if (error.field) showErrors([{ field: error.field, message: error.message }]);
    }
  } finally {
    await loadStudies();
    setBusy(false);
  }
}

let profileRequest;
async function loadAgentProfiles() {
  profileRequest?.abort();
  profileRequest = new AbortController();
  const { signal } = profileRequest;
  const hint = byId("profile-hint");
  agentProfile.disabled = true;
  agentProfile.options.length = 1;
  byId("expand-option").hidden = true;
  byId("expand-option").open = false;
  byId("expand-search").disabled = true;
  setLimitOptions(byId("upload-f2"));
  byId("upload-f2").disabled = true;
  hint.textContent = "Загрузка…";
  try {
    const { items } = await readResponse(await fetch("/agent-models", { signal, cache: "no-store" }));
    if (signal.aborted) return;
    for (const item of items) {
      const option = new Option(item.model, item.id);
      option.dataset.limit = item.money_limit;
      option.dataset.trials = item.search_trials;
      agentProfile.add(option);
    }
    agentProfile.disabled = !items.length;
    hint.textContent = "";
  } catch {
    if (!signal.aborted) hint.textContent = "Список моделей недоступен.";
  }
}

agentProfile.addEventListener("change", () => {
  const option = agentProfile.selectedOptions[0];
  byId("expand-option").hidden = !option.value;
  byId("expand-search").disabled = !option.value;
  byId("upload-f2").disabled = !option.value;
  byId("expand-label").textContent = option.value
    ? "До " + option.dataset.trials + " опытов при меньшем лимите в регламенте" : "";
  byId("profile-hint").textContent = option.value ? "До " + option.dataset.limit + " ₽" : "";
});

byId("new").addEventListener("click", () => {
  clearSelection();
  form.reset();
  for (const input of inputs) delete input.parentElement.dataset.filename;
  loadAgentProfiles();
  workspace(true);
  form.hidden = false;
  byId("workspace-title").textContent = "Новое исследование";
  byId("workspace-title").focus();
});
byId("back").addEventListener("click", () => {
  if (busy) return;
  clearSelection();
  workspace(false);
  byId("library-title").focus();
});
const guide = byId("guide");
byId("guide-open").addEventListener("click", () => guide.showModal());
byId("guide-close").addEventListener("click", () => guide.close());
form.addEventListener("change", (event) => {
  const input = event.target;
  if (input.type === "file") {
    if (input.files.length) input.parentElement.dataset.filename = input.files[0].name;
    else delete input.parentElement.dataset.filename;
  }
  clearSelection();
});
byId("edit").addEventListener("click", () => {
  clearSelection();
  form.hidden = false;
  byId("workspace-title").textContent = "Новое исследование";
  inputs[0].focus();
});
form.addEventListener("submit", submitMaterials);
byId("validate").addEventListener("click", () => runCommand(checkMaterials));
byId("refresh").addEventListener("click", refreshStudies);
byId("open-source").addEventListener("click", () => openStudy(currentStudy.repeat_of));
byId("repeat").addEventListener("click", () => runCommand(async () => {
  activity.textContent = "Создаём повтор…";
  const offer = currentStudy.repeat_budget;
  const body = new URLSearchParams();
  if (offer && byId("repeat-budget").checked) body.set("budget_profile", offer.id);
  if (byId("repeat-f2").value) body.set("confirmation_limit", byId("repeat-f2").value);
  const created = await studyCommand("repeat", body.size ? body : undefined);
  const next = await readStudy(created.id);
  clearSelection();
  form.hidden = true;
  showStudy(next);
  byId("workspace-title").focus();
}));
refreshStudies();

byId("prepare").addEventListener("click", () => runCommand(async () => {
  const { id } = currentStudy;
  activity.textContent = "Готовим выборки…";
  await studyCommand("prepare");
  showStudy(await readStudy(id));
}));

byId("start").addEventListener("click", () => runCommand(async () => {
  const { id } = currentStudy;
  activity.textContent = "Запускаем расчёт…";
  await studyCommand("start");
  showStudy(await readStudy(id));
  activity.textContent = "";
}));


function ruleText(rule) {
  if (rule.op === "and") return rule.args.map(ruleText).join(" и ");
  const signs = { le: "≤", ge: "≥", eq: "=", in: "в списке" };
  return rule.feature + " " + signs[rule.op] + " " + (Array.isArray(rule.value) ? rule.value.join(", ") : rule.value);
}

function percent(value) {
  return (value * 100).toLocaleString("ru-RU", { maximumFractionDigits: 2 });
}

function points(value) {
  return value == null ? "—" : percent(value) + " п. п.";
}

function condition(spec) {
  if (spec.kind === "segment") return ruleText(spec.rule);
  return spec.feature + (spec.kind === "noise" ? " · шум до " + spec.parameters.amplitude
    : " · пропуски " + percent(spec.parameters.fraction) + "%");
}

function withEvidence(label, paragraphs) {
  const details = document.createElement("details");
  const title = document.createElement("summary");
  title.textContent = label;
  details.append(title);
  for (const line of paragraphs.filter(Boolean)) {
    const p = document.createElement("p");
    p.textContent = line;
    details.append(p);
  }
  return details;
}

function showSearch(study, previous) {
  const records = study.search || [];
  const section = byId("search-results");
  section.hidden = !records.length;
  if (!records.length) return;
  const same = previous?.id === study.id;
  if (!same || previous.stage !== study.stage) section.open = false;
  if (same && records.length === previous.search?.length) return;
  const target = byId("search-table");
  const expanded = new Set([...target.querySelectorAll("details[open]")].map(item => item.dataset.id));
  const completed = records.filter(record => record.status === "completed").length;
  byId("search-title").textContent = "Проверено на F1 · " + completed;
  const labels = { completed: "Проверено", rejected: "Отклонено", error: "Ошибка" };
  target.replaceChildren(makeTable("", ["Условие", "Снижение точности", "Статус"], records.map(record => {
    const name = record.parameters ? condition(record.parameters) : record.proposal.feature;
    const evidence = withEvidence(name, [
      record.result?.selected == null ? "" : "В группе " + record.result.selected + " · Вне группы " + record.result.reference,
      record.reason || record.result?.reason,
      "Исследователь · " + record.proposal.reason,
      "Критик · " + record.critique.reason,
      record.proposal.sources.join(", "),
    ]);
    evidence.dataset.id = record.decision_id;
    evidence.open = expanded.has(record.decision_id);
    return [evidence, points(record.result?.effect), labels[record.status] || record.status];
  })));
}

function showSearchControl(study) {
  clearTimeout(searchTimer);
  const job = study.search_job;
  const active = pending.has(job?.status);
  const open = study.stage === "поиск";
  const model = study.agent_model;
  const budget = study.model_budget;
  const calls = budget?.calls_used ?? 0;
  const cost = ((budget?.usage_microrub ?? 0) / 1e6).toLocaleString("ru-RU", { maximumFractionDigits: 2 });
  const done = job?.status === "завершена";
  const failed = open && job?.status === "ошибка";
  const expired = failed && (job.finished != null ? job.finished >= job.deadline : job.reason === "Истёк срок поиска.");
  const canSearch = open && !active && !done && !expired && model && model.max_calls - calls >= 2;
  byId("search").hidden = !canSearch;
  byId("search").textContent = failed ? "Продолжить поиск" : "Запустить поиск";
  byId("stop").hidden = done || (!open && study.stage !== "базовый расчёт");
  const usage = model ? model.model + " · " + calls + " из " + model.max_calls + " запросов · "
    + cost + " из " + model.money_limit + " ₽" : "";
  byId("search-model").textContent = canSearch && !calls
    ? model.model + " · " + model.max_calls + " запросов · до " + model.money_limit + " ₽"
    : (active || canSearch) ? usage : "";
  byId("usage").textContent = !active && !canSearch ? usage : "";
  const reason = (job?.reason || "").replace(/^(?:ValueError|TimeoutError|TypeError):\s*/, "");
  const invalid = reason.startsWith("Ответ не соответствует схеме");
  byId("search-reason").textContent = done ? reason : "";
  byId("search-job").textContent = expired ? "Время поиска истекло."
    : failed ? (invalid ? "Ответ модели не прошёл проверку." : reason)
    : open && !model ? "Модель агентов не выбрана." : "";
  const freeze = byId("freeze");
  const primary = !canSearch || study.search?.length;
  // An empty plan can still be frozen explicitly from the study details.
  const parent = primary ? byId("confirm").parentElement : byId("settings");
  if (freeze.parentElement !== parent) {
    if (primary) byId("confirm").before(freeze);
    else parent.append(freeze);
  }
  freeze.classList.toggle("primary", !canSearch);
  freeze.hidden = !open || active;
  if (!active) return;
  const refresh = async () => {
    try {
      const latest = await readStudy(study.id);
      if (currentStudy !== study) return;
      showStudy(latest);
      if (!pending.has(latest.search_job?.status)) await loadStudies();
    } catch {
      if (currentStudy === study) searchTimer = setTimeout(refresh, 3000);
    }
  };
  searchTimer = setTimeout(refresh, 1000);
}

byId("assess-new").addEventListener("click", () => showConfirmation(currentStudy, true));
byId("assess-old").addEventListener("click", () => showConfirmation(currentStudy, false));

function showConfirmation(study, useReview = true) {
  const report = study.confirmation;
  const planned = study.stage === "план зафиксирован";
  const final = study.stage === "итоги";
  const compare = final && report?.reassessment;
  const review = useReview && compare;
  byId("assessment-mode").hidden = !compare;
  byId("assess-new").setAttribute("aria-pressed", String(useReview));
  byId("assess-old").setAttribute("aria-pressed", String(!useReview));
  if (compare) byId("workspace-title").textContent = review ? "Пересчёт на F2" : studyTitle(study);
  byId("confirm").hidden = !planned;
  const exportsPath = "/studies/" + encodeURIComponent(study.id) + "/exports/";
  const conclusion = byId("conclusion");
  const group = document.querySelector(final ? ".title-row .actions" : ".downloads");
  if (conclusion.parentElement !== group) group.prepend(conclusion);
  conclusion.hidden = false;
  conclusion.href = exportsPath + "o1";
  byId("journal").hidden = !report && !study.search?.length && !study.search_job;
  byId("journal").href = exportsPath + "o2";
  byId("replay-package").hidden = !final;
  byId("replay-package").href = exportsPath + "o3";

  const state = byId("confirmation-state");
  const measured = (study.search || []).filter(r => r.status === "completed").length;
  const progress = count => "F1 · " + measured + " → F2 · " + count;
  const table = byId("confirmation-table");
  const expanded = new Set([...table.querySelectorAll("details[open]")].map(el => el.dataset.id));
  table.replaceChildren();
  state.textContent = "";
  if (!report) {
    if (byId("freeze").hidden || !byId("search").hidden && !study.search?.length) return;
    const selected = study.candidates || [];
    state.textContent = progress(selected.length);
    if (selected.length) {
      const records = new Map(study.search.map(item => [item.experiment_id, item]));
      table.append(makeTable("", ["Условие", "Снижение точности на F1"], selected.map(id => {
        const record = records.get(id);
        return [condition(record.parameters), points(record.result.effect)];
      })));
    }
    return;
  }
  const { candidates, threshold } = report.plan;
  if (!candidates.length) {
    state.textContent = "Нет условий для проверки.";
    if (planned) byId("confirm").textContent = "Завершить исследование";
    return;
  }
  byId("confirm").textContent = "Проверить на F2";
  if (planned) {
    state.textContent = progress(candidates.length);
    const list = document.createElement("ul");
    for (const candidate of candidates) {
      const entry = document.createElement("li");
      entry.textContent = condition(candidate.spec);
      list.append(entry);
    }
    table.append(list);
  }
  if (!report.results?.length) return;
  const specs = new Map(candidates.map(candidate => [candidate.id, candidate.spec]));
  const revised = new Map((review?.results || []).map(r => [r.candidate_id, r]));
  const rows = report.results.map(original => ({ ...original, ...revised.get(original.candidate_id) }));
  const exploratory = review || report.plan.mode === "exploratory";
  const passedTest = result => ["подтверждено", "порог пройден"].includes(result.status);
  const passed = rows.filter(passedTest).length;
  const signals = rows.filter(r => r.status === "обнаружен сигнал").length;
  const negative = rows.filter(r => ["не подтверждено", "порог не пройден"].includes(r.status)).length;
  const missing = rows.length - passed - signals - negative;
  const totals = document.createElement("span");
  totals.className = "totals";
  function count(label, number, style = "") {
    const text = document.createElement("span");
    text.textContent = label + " · " + number;
    if (number) text.className = style;
    totals.append(text);
  }
  count(exploratory ? "Порог пройден" : "Подтверждено", passed, "positive");
  if (review || report.plan.signal_tests) count("Сигналы", signals, "signal");
  count("Не подтверждено", negative);
  if (missing) count("Без оценки", missing);
  state.append(totals);
  const results = makeTable("", ["Условие", "Снижение точности", "Результат"], rows.map((result, index) => {
    const spec = result.spec || specs.get(result.candidate_id);
    const name = condition(spec);
    const original = report.results[index];
    const sizes = spec.kind === "segment" ? "В группе " + result.measurements?.selected +
      " · Вне группы " + result.measurements?.reference : "Пар наблюдений · " + result.measurements?.selected;
    const evidence = withEvidence(name, [
      result.measurements?.selected == null ? "" : sizes,
      result.lower == null ? "" : "Нижняя граница · " + points(result.lower) + " · Порог " + points(threshold),
      result.reason,
      review && original.lower != null ? "Было · " + original.status + " · Граница " + points(original.lower) : "",
    ]);
    evidence.dataset.id = result.candidate_id;
    evidence.open = expanded.has(result.candidate_id);
    const minimum = report.plan.min_group;
    const smaller = Math.min(result.measurements?.selected, result.measurements?.reference);
    const status = result.status === "недостаточно данных" && smaller < minimum
      ? "Мало данных (" + smaller + " из " + minimum + ")" : result.status;
    return [evidence, points(result.measurements?.effect), status.charAt(0).toUpperCase() + status.slice(1)];
  }));
  for (const [index, result] of rows.entries()) {
    if (passedTest(result)) {
      results.tBodies[0].rows[index].classList.add("passed");
    } else if (result.status === "обнаружен сигнал") {
      results.tBodies[0].rows[index].classList.add("signal");
    }
  }
  table.append(results);
}

for (const action of ["search", "stop", "freeze", "confirm"]) {
  byId(action).addEventListener("click", () => runCommand(async () => {
    const id = currentStudy.id;
    if (action === "confirm") activity.textContent = "Проверяем на F2…";
    await studyCommand(action);
    showStudy(await readStudy(id));
  }));
}
