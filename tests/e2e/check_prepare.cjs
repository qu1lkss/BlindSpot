const assert = require("node:assert/strict");
const { chromium } = require("playwright");

async function check(url) {
  const browser = await chromium.launch({ channel: "chrome" });
  try {
    const page = await browser.newPage();
    const list = await (await page.request.get(url + "/studies")).json();
    const study = list.items.find(item => item.stage === "проверена" && (!process.argv[3] || item.id === process.argv[3]));
    assert.ok(study, "Сначала загрузите и проверьте независимый пример");
    await page.goto(url);
    await page.getByRole("button", { name: "Открыть исследование " + study.id }).click();
    await page.getByRole("button", { name: "Подготовить выборки" }).click();
    await page.locator("#start").waitFor();
    assert.match(await page.locator("#split").innerText(), /F1 · 600\s+F2 · 400/);
    assert.equal(await page.locator("#prepare").isVisible(), false);
    console.log("OK — подготовка выборок через браузер");
  } finally {
    await browser.close();
  }
}

check(process.argv[2]).catch(error => { console.error(error); process.exitCode = 1; });
