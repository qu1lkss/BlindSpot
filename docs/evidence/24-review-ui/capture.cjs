// Нативные снимки рабочего интерфейса с локальным API. Без подмены ответов и правки DOM.
const {chromium} = require('playwright');
const {join} = require('node:path');
const fs = require('node:fs');
const assert = require('node:assert/strict');

async function run(url, bundle, output, workspace) {
  const browser = await chromium.launch({channel: 'chrome', headless: true});
  const page = await browser.newPage({viewport: {width: 826, height: 1900}, deviceScaleFactor: 2, locale: 'ru-RU'});
  const bad = [];
  page.on('pageerror', e => bad.push(e.message));
  page.on('response', r => {if (!r.ok()) bad.push([r.status(), r.url()])});
  page.setDefaultTimeout(26000);
  const select = s => page.locator(s);
  const hit = s => select(s).click();
  const snap = async (name, until, from='.title-row') => {
    await page.mouse.move(0, 0);
    await page.evaluate(() => document.fonts.ready);
    const top = await select(from).boundingBox();
    const bottom = await select(until).boundingBox();
    const left = Math.floor(top.x - 14), y = Math.floor(top.y - 9);
    const clip = {x: left, y, width: Math.ceil(top.width + 28), height: Math.ceil(bottom.y + bottom.height + (until.includes('nth-child') ? 1 : 12) - y)};
    await page.screenshot({path: join(output, name + '.png'), clip});
    console.log(name, clip);
  };
  try {
    console.log('Chromium', browser.version(), 'Playwright', require('playwright/package.json').version);
    await page.goto(url);
    await hit('#new');
    const example = fs.existsSync(join(bundle, 'data.csv'));
    for (const file of ['model.onnx',example ? 'data.csv' : 'data.parquet','passport.json','policy.json','methods.json']) {
      await select('#' + file.split('.')[0]).setInputFiles(join(bundle, file));
    }
    await select('#agent-profile').selectOption({label:'offline-simulator'});
    await snap('01-upload', '#upload .actions');
    await hit('#upload button[type=submit]');
    await hit('#prepare');
    await hit('#start');
    await hit('#search');
    await select('#search-table tbody tr:nth-child(4)').waitFor({state:'attached'});
    await hit('#search-title');
    await snap('02-running', '#search-table tbody tr:nth-child(4)');
    await hit('#search-title');
    fs.writeFileSync(join(workspace, 'search-captured'), '');
    await select('#workspace-title').filter({hasText:'Поиск завершён'}).waitFor();
    await snap('02-search', '#confirmation-table tbody tr:nth-child(4)');
    await snap('02-search-full', '#confirmation-table');
    await hit('#freeze');
    await select('#confirm').waitFor();
    const n = await select('#confirmation-table li').count();
    assert(example ? n > 0 : n === 10);
    await snap('03-plan-short', '#confirmation-table li:nth-child(4)');
    await snap('03-plan', '#confirmation-table li:last-child');
    for (let i=0; i<200 && !fs.existsSync(join(workspace, 'unsealed')); i++) await page.waitForTimeout(25);
    assert(fs.existsSync(join(workspace, 'unsealed')));
    await hit('#confirm');
    await select('#confirmation-table tbody tr').first().waitFor();
    assert.equal(await select('#confirmation-table tbody tr').count(), n);
    if (!example) {
      assert.equal(await select('#confirmation-table tr.passed').count(), 9);
      assert.equal(await select('#confirmation-table tr.signal').count(), 1);
    }
    await hit('#confirmation-table tbody tr:first-child summary');
    await snap('04-results', '#confirmation-table tbody tr:nth-child(3)');
    await snap('04-results-full', '#confirmation-table');
    await hit('#conclusion');
    await select('article').first().waitFor();
    assert.equal(await select('article').count(), n);
    await snap('05-conclusion','article:first-of-type', 'header');
    assert.deepEqual(bad, []);
  } catch(e) {
    console.error((await select('body').innerText()).slice(0, 1200), bad);
    throw e;
  } finally {
    await browser.close();
  }
}
run(...process.argv.slice(2)).catch(e => {console.error(e);process.exitCode = 1});
