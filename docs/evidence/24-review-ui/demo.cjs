// Кнопки заполняют настоящую форму. Прогнозы, отбор групп и проверку F2 выполняет BlindSpot.
const { chromium } = require("playwright");
const { join } = require("node:path");
const assert = require("node:assert/strict");

async function demo(url, mode, ...available) {
  const check = mode === "check";
  const key = process.env.BLINDSPOT_DEMO_KEY;
  delete process.env.BLINDSPOT_DEMO_KEY;
  const browser = await chromium.launch({
    channel: "chrome", headless: check, chromiumSandbox: true,
    args: ["--disable-background-networking", "--disable-sync", "--no-first-run"]
  });
  const problems = [];
  try {
    const context = await browser.newContext({
      locale: "ru-RU", viewport: check ? {width: 1280, height: 820} : null, serviceWorkers: "block"
    });
    await context.route("**/*", route => {
      const request = route.request();
      if (new URL(request.url()).origin !== url) {
        problems.push("Запрещён сторонний запрос");
        return route.abort();
      }
      return route.continue({ headers: {...request.headers(), "x-blindspot-demo": key}});
    });
    const page = await context.newPage();
    page.on("pageerror", e => problems.push(e.message));
    page.on("response", r => {if (!r.ok()) problems.push([r.status(), r.url()])});
    const local = {
      example: ["examples/binary", "data.csv"],
      credit: ["data/portfolio/BlindSpot/credit-default", "data.parquet"]
    };
    // Браузер передаёт только идентификатор заранее разрешённого комплекта.
    await page.exposeFunction("loadDemoBundle", async name => {
      if (!available.includes(name) || new URL(page.url()).origin !== url) throw Error("Комплект недоступен");
      const [folder, data] = local[name];
      for (const file of ["model.onnx", data, "passport.json", "policy.json", "methods.json"]) {
        await page.locator("#" + file.split(".")[0]).setInputFiles(join(folder, file));
      }
      await page.locator("#agent-profile").selectOption({label: "offline-simulator"});
    });
    await page.addInitScript(choices => {
      window.addEventListener("DOMContentLoaded", () => {
        const banner = document.createElement("div");
        banner.className = "frame";
        banner.style.cssText = "margin-bottom:14px;font:500 14px/1.4 Inter,system-ui;color:#122f39";
        banner.textContent = "Локальная демонстрация · Ответы агентов имитируются · Расходы условные";
        document.body.prepend(banner);
        const form = document.getElementById("upload");
        if (!form) return;
        const group = document.createElement("div");
        group.className = "actions";
        group.style.cssText = "margin-bottom:1.1rem";
        const desc = document.createElement("span");
        desc.setAttribute("role", "status");
        desc.textContent = "Выбери комплект для загрузки";
        const submit = form.querySelector("button[type=submit]");
        const clear = () => {
          submit.disabled = true;
          desc.textContent = "Выбери комплект для загрузки";
          for (const b of group.querySelectorAll("button")) b.setAttribute("aria-pressed", "false");
        };
        document.getElementById("new").addEventListener("click", clear);
        for (const [id, title] of [["credit","Кредиты"],["example","Учебный пример"]]) {
          if (!choices.includes(id)) continue;
          const button = document.createElement("button");
          button.type = "button";
          button.id = "demo-" + id;
          button.textContent = title;
          group.append(button);
          button.addEventListener("click", async () => {
            clear();
            desc.textContent = "Заполняем форму…";
            for (const b of group.querySelectorAll("button")) b.disabled = true;
            try {
              await window.loadDemoBundle(id);
              button.setAttribute("aria-pressed", "true");
              desc.textContent = id === "credit" ? "Кредитная модель · 7 500 строк" : "Синтетические данные · 1 000 строк";
              submit.disabled = false;
            } catch (e) {
              desc.textContent = "Не удалось открыть комплект. Выбери его повторно.";
            } finally {
              for (const b of group.querySelectorAll("button")) b.disabled = false;
            }
          });
        }
        group.append(desc);
        form.querySelector("fieldset").prepend(group);
      });
    }, available);
    await page.goto(url);
    if (!check) {
      await page.waitForEvent("close", {timeout:0}).catch(() => {});
      return;
    }
    // Проверяем обе демонстрации последовательными нажатиями в том же окне.
    const click = selector => page.locator(selector).click();
    const snap = async name => {
      if (process.env.BLINDSPOT_TEST_SHOTS) await page.screenshot({path:join(process.env.BLINDSPOT_TEST_SHOTS, name + ".png")});
    };
    assert.equal((await context.request.get(url)).status(), 403);
    for (const name of available) {
      await click("#new");
      await click("#demo-" + name);
      await page.locator("#upload button[type=submit]:enabled").waitFor();
      await snap(name + "-form");
      assert.equal(await page.locator(".file[data-filename]").count(), 5);
      assert.equal((await page.locator("#agent-profile option:checked").innerText()), "offline-simulator");
      await click("#upload button[type=submit]");
      await click("#prepare");
      await click("#start");
      await click("#search");
      await page.locator("#workspace-title").filter({hasText:"Поиск завершён"}).waitFor();
      await click("#freeze");
      await page.locator("#confirm").waitFor();
      const n = name === "credit" ? 10 : 20;
      assert.equal(await page.locator("#confirmation-table li").count(), n);
      await click("#confirm");
      await page.locator("#confirmation-table tbody tr").first().waitFor();
      assert.equal(await page.locator("#confirmation-table tbody tr").count(), n);
      if (name === "credit") {
        assert.equal(await page.locator("#confirmation-table tr.passed").count(), 9);
        assert.equal(await page.locator("#confirmation-table tr.signal").count(), 1);
      }
      await click("#confirmation-table tbody tr:first-child summary");
      await snap(name + "-results");
      console.log(name, await page.locator("#confirmation-state").innerText());
      await click("#conclusion");
      await page.locator("article").first().waitFor();
      assert.equal(await page.locator("article").count(), n);
      await page.goto(url);
    }
    assert.deepEqual(problems, []);
    console.log("OK — кнопки, форма, поиск, план, F2 и HTML-отчёт. Сторонних запросов страницы нет.");
  } finally {
    await browser.close();
  }
}
demo(...process.argv.slice(2)).catch(e => { console.error(e); process.exitCode = 1; });
