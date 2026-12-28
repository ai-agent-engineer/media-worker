#!/usr/bin/env node
'use strict';
// The first screen of a playable as a picture (9:16), for places that show a creative by its still.
//   node playable/shot.js in.html out.jpg [in2.html out2.jpg …]        exit 1 = a file gave no picture
// The page gets an MRAID stub and no network (requests are dropped, and the browser's own way out is a dead proxy): everything a playable needs is inside its file. The picture is taken SETTLE ms after the page has
// loaded, when the game's own entrance is over; a page that is still one flat colour then is looked at again, LOOKS times in all.
const fs = require('fs');
const { chromium } = require('playwright');
const VIEW = { width: 405, height: 720 }, SCALE = 2;      // 810 × 1440
const SETTLE = 3000, LOOKS = 4, FLAT = 30000;              // bytes: an 810 × 1440 JPEG of one colour is about 12 kB, the plainest first screen of 84 playables is 75 kB
const AD = 'https://playable.test/ad.html';
const MRAID = `(() => { let state = 'loading'; const L = {};
 window.mraid = { getVersion: () => '2.0', getState: () => state, addEventListener: (n, f) => { (L[n] = L[n] || []).push(f); }, removeEventListener() {},
 isViewable: () => true, open() {}, close() {}, getPlacementType: () => 'interstitial', useCustomClose() {} };
 setTimeout(() => { state = 'default'; (L.ready || []).forEach(f => f()); }, 200); })();`;

async function shot(browser, src, out) {
  const ctx = await browser.newContext({ viewport: VIEW, deviceScaleFactor: SCALE, isMobile: true, hasTouch: true });
  try {
    const page = await ctx.newPage();
    const body = fs.readFileSync(src);
    await page.route('**/*', (r) => (r.request().url() === AD ? r.fulfill({ body, contentType: 'text/html; charset=utf-8' }) : r.abort()));
    await page.addInitScript(MRAID);
    await page.goto(AD, { waitUntil: 'load', timeout: 30000 });
    let pic = null;
    for (let k = 0; k < LOOKS; k++) {
      await page.waitForTimeout(SETTLE);
      pic = await page.screenshot({ type: 'jpeg', quality: 88 });
      if (pic.length > FLAT) break;
    }
    if (pic.length <= FLAT) throw new Error('the page stays empty');
    fs.writeFileSync(out, pic);
    return pic.length;
  } finally { await ctx.close(); }
}

(async () => {
  const args = process.argv.slice(2);
  if (!args.length || args.length % 2) { console.error('usage: shot.js in.html out.jpg [in2.html out2.jpg …]'); process.exit(2); }
  const pairs = args.flatMap((a, i) => (i % 2 ? [] : [[a, args[i + 1]]]));
  const browser = await chromium.launch({ ...(process.env.SHOT_CHANNEL ? { channel: process.env.SHOT_CHANNEL } : {}),
    args: ['--proxy-server=127.0.0.1:9', '--proxy-bypass-list=<-loopback>', '--force-webrtc-ip-handling-policy=disable_non_proxied_udp'] });
  let bad = 0;
  await Promise.all([...Array(Math.min(6, pairs.length))].map(async () => {
    for (let p; (p = pairs.shift());) {
      try { console.log(`picture ${await shot(browser, ...p)} bytes`); } catch (e) { bad++; console.log('no picture: ' + String(e.message).split('\n')[0]); }
    }
  }));
  await browser.close();
  process.exit(bad ? 1 : 0);
})();
