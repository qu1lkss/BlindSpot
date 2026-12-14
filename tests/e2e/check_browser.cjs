const assert = require("node:assert/strict");
const { chromium } = require("playwright");

async function check(address, screenshot) {
  const browser = await chromium.launch({ channel: "chrome", headless: true });
  try {
    const page = await browser.newPage({ viewport: { width: 1100, height: 650 } });
    await page.goto(address);
    const empty = page.getByText("Сохранённых исследований пока нет.", { exact: true });
    await empty.waitFor();
    if (screenshot) await page.screenshot({ path: screenshot });
    const refresh = page.getByRole("button", { name: "Обновить" });
    await page.route("**/studies", (route) => route.abort());
    await refresh.click();
    await page.getByText("Не удалось загрузить исследования.", { exact: false }).waitFor();
    await page.unroute("**/studies");
    await refresh.click();
    await empty.waitFor();
    assert.equal(await page.title(), "Исследования · BlindSpot");
    console.log("OK — пустой список, ошибка чтения, повторная загрузка");

    const study = {
      id: "a0123456-7890-4abc-8172-dead00000000", stage: "итоги", created_at: "2026-01-01T10:00:00Z",
      revision: 5, can_repeat: true, confirmation_limit: 5, repeat_budget: { max_calls: 50, money_limit: 150, max_tokens: 8192 },
      agent_model: { model: "qwen3.6-35b-a3b", max_calls: 50, money_limit: 150 },
      confirmation: {
        plan: { threshold: 0.05, candidates: [{ id: "trial1", spec: {
          kind: "segment", rule: { feature: "AGE", op: "le", value: 30 },
        } }] },
        results: [{ candidate_id: "trial1", measurements: { effect: 0.12 }, lower: 0.07, status: "подтверждено" }],
      },
    };
    await page.route("**/studies", route => route.fulfill({ json: { items: [study] } }));
    await page.route("**/studies/" + study.id, route => route.fulfill({ json: study }));
    await refresh.click();
    await page.getByRole("button", { name: "Открыть исследование " + study.id }).click();
    await page.locator("#repeat").waitFor();
    assert.equal(await page.locator("#repeat-f2").inputValue(), "10");
    await page.locator("#repeat-f2").selectOption("20");
    assert.equal(await page.locator("#library").isVisible(), false);
    assert.doesNotMatch(await page.locator("body").innerText(), /Новые лимиты|Те же данные|Платный поиск|ревизия|trial1/);
    assert.match(await page.locator("#confirmation-table").innerText(), /AGE ≤ 30.*12 п\. п\./s);
    await page.setViewportSize({ width: 375, height: 812 });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    assert.equal(await page.locator("#repeat-budget").isVisible(), false);
    await page.locator("#settings summary").click();
    assert.equal(await page.locator("#repeat-budget").isChecked(), true);
    assert.match(await page.locator("#budget-label").innerText(), /8\s?192 токенов/);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    if (screenshot) await page.screenshot({ path: screenshot + ".limits.png", fullPage: true });
    await page.locator("#back").click();
    await page.locator("#new").click();
    assert.equal(await page.getByRole("link", { name: "Заключение" }).count(), 0);
    assert.equal(await page.locator("#repeat").isVisible(), false);
    assert.equal(await page.locator("#repeat-limit").isVisible(), false);
    console.log("OK — итоги, параметры повтора и переход к новой загрузке");

    const savedResults = {
      ...study, repeat_of: "previous",
      confirmation: {
        plan: { ...study.confirmation.plan, mode: "exploratory", m: 1, method: "hoeffding-bonferroni" },
        results: [{ candidate_id: "trial1", measurements: { selected: 333, reference: 1534, effect: 0.079 },
          lower: -0.0194, status: "порог не пройден" }],
        reassessment: { mode: "exploratory", results: [{ candidate_id: "trial1", status: "обнаружен сигнал",
          reason: "Нижняя граница не превысила порог.", lower: 0.02369, adjusted_p: 0.000001 }] },
      },
    };
    await page.route("**/studies/" + study.id, route => route.fulfill({ json: savedResults }));
    await page.locator("#back").click();
    await page.getByRole("button", { name: "Открыть исследование " + study.id }).click();
    await page.locator("#confirmation-table tr.signal").waitFor({ timeout: 3000 });
    const commandLog = [];
    const recordPost = request => { if (request.method() === "POST") commandLog.push(request.url()); };
    page.on("request", recordPost);
    await page.locator("#confirmation-table summary").click();
    assert.match(await page.locator("#confirmation-table").innerText(), /2,37 п\. п\./);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    if (screenshot) await page.screenshot({ path: screenshot + ".signal.png", fullPage: true });
    await page.getByRole("button", { name: "Исходная оценка" }).click();
    assert.match(await page.locator("#confirmation-table").innerText(), /-1,94 п\. п\./);
    assert.equal(await page.locator("#confirmation-table tr.signal").count(), 0);
    await page.getByRole("button", { name: "Новая оценка" }).click();
    assert.equal(await page.locator("#confirmation-table tr.signal").count(), 1);
    assert.equal(await page.locator("#confirm").isVisible(), false);
    assert.deepEqual(commandLog, []);
    page.off("request", recordPost);
    await page.locator("#back").click();
    await page.locator("#new").click();
    console.log("OK — переключение оценок без отправки команд");

    const interrupted = {
      ...study, stage: "поиск", confirmation: null, can_repeat: false, repeat_budget: null,
      search_job: { status: "ошибка", reason: "ValueError: Ответ не соответствует схеме, значениям или ссылкам задания.",
        deadline: Date.now() / 1000 - 36000, finished: Date.now() / 1000 - 37200 },
      agent_model: { model: "qwen3.6-35b-a3b", max_calls: 50, money_limit: 150 },
      model_budget: { calls_used: 6, accounted_microrub: 4489400, usage_microrub: 4489400 },
      search: [{ status: "completed", proposal: { feature: "AGE", sources: [] }, critique: {},
        parameters: study.confirmation.plan.candidates[0].spec, experiment_id: "trial1", result: { effect: 0.12 } }],
      candidates: ["trial1"],
    };
    await page.route("**/studies/" + study.id, route => route.fulfill({ json: interrupted }));
    await page.locator("#back").click();
    await page.getByRole("button", { name: "Открыть исследование " + study.id }).click();
    await page.locator("#search").waitFor();
    assert.equal(await page.locator("#search").innerText(), "Продолжить поиск");
    assert.doesNotMatch(await page.locator("body").innerText(), /ValueError|схеме, значениям/);
    assert.match(await page.locator("#search-model").innerText(), /6 из 50/);
    assert.equal(await page.locator("#freeze").isVisible(), true);
    assert.equal(await page.locator("#confirm").isVisible(), false);
    assert.equal(await page.locator("#confirmation-table tbody tr").count(), 1);
    if (screenshot) await page.screenshot({ path: screenshot + ".pause.png", fullPage: true });
    console.log("OK — продолжение после ошибки ответа, счётчик и сохранённый кандидат");

    const running = {
      ...interrupted, search_job: { status: "выполняется" },
      model_budget: { calls_used: 50, accounted_microrub: 110737100, usage_microrub: 55850700 },
    };
    await page.route("**/studies/" + study.id, route => route.fulfill({ json: running }));
    await page.locator("#back").click();
    await page.getByRole("button", { name: "Открыть исследование " + study.id }).click();
    const counter = page.locator("#search-model");
    await counter.filter({ hasText: "50 из 50" }).waitFor();
    assert.match(await counter.innerText(), /55,85 из 150 ₽/);
    if (screenshot) await counter.screenshot({ path: screenshot + ".pending.png" });
    running.search_job.status = "завершена";
    running.model_budget = { calls_used: 50, accounted_microrub: 57067700, usage_microrub: 57067700 };
    await page.locator("#settings summary").click();
    const usage = page.locator("#usage");
    await usage.waitFor({ timeout: 5000 });
    assert.match(await usage.innerText(), /57,07 из 150 ₽/);
    if (screenshot) await usage.screenshot({ path: screenshot + ".settled.png" });
    console.log("OK — резерв исключён из суммы, расходы обновились после ответа");

    const saved = {
      ...running, stage: "план зафиксирован", revision: 30, confirmation_limit: 10,
      search: Array.from({ length: 24 }, (_, i) => ({
        ...interrupted.search[0], decision_id: "d" + i, experiment_id: "e" + i,
        parameters: { kind: "segment", rule: { feature: "AGE", op: "le", value: 30 + i } },
      })),
    };
    const candidates = saved.search.slice(0, 10).map(r => ({ id: r.experiment_id, spec: r.parameters }));
    saved.confirmation = { plan: { m: 10, candidates, threshold: 0.05 }, opened: null, results: null };
    await page.route("**/studies/" + study.id, route => route.fulfill({ json: saved }));
    const commands = [];
    await page.route("**/studies/" + study.id + "/*", route => {
      const request = route.request();
      commands.push([request.method(), new URL(request.url()).pathname, request.headers()["if-match"]]);
      return route.fulfill({ json: saved.confirmation });
    });
    await page.locator("#back").click();
    await page.getByRole("button", { name: "Открыть исследование " + study.id }).click();
    const confirm = page.getByRole("button", { name: "Проверить на F2" });
    await confirm.waitFor();
    assert.equal(await page.locator("#confirmation-table li").count(), 10);
    assert.equal(await page.locator("#confirmation-state").innerText(), "F1 · 24 → F2 · 10");
    for (const button of ["search", "repeat", "freeze"]) {
      assert.equal(await page.locator("#" + button).isVisible(), false);
    }
    if (screenshot) await page.screenshot({ path: screenshot + ".plan.png", fullPage: true });
    await Promise.all([page.waitForResponse("**/studies/" + study.id + "/confirm"), confirm.click()]);
    assert.deepEqual(commands, [["POST", "/studies/" + study.id + "/confirm", "30"]]);
    console.log("OK — десять сохранённых гипотез, одна команда F2 без запуска поиска");
  } finally {
    await browser.close();
  }
}

check(process.argv[2], process.argv[3]).catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
