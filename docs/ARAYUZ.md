# GÖREV: Arayüz Sistemini Projeye Uygula

Bölümler numaralıdır. **Bölüm 1 (Tema Geçişi)** en önemlisidir; tüm renkler CSS değişkenlerinden gelmelidir.

## Kurallar
- Renkleri koda sabit yazma, hep `var(--...)` kullan.
- Koyu temada yazı/zemin kontrastı en az `4.5:1` olsun.
- SVG ve grafik renkleri de değişkenlerden gelsin.
- Projede sabit yazılmış renk (`#fff` gibi) varsa değişkene çevir.

---

## BÖLÜM 1 — TEMA GEÇİŞİ (iOS Tarzı: Açık / Koyu / Sisteme Göre)

### Nasıl Çalışır?
- Üç mod: **Açık** (güneş), **Koyu** (ay), **Sistem** (ekran simgesi).
- Düğmenin arkasında bir vurgu kutusu vardır; seçim değişince yaylanarak yeni simgeye kayar.
- Basılan simgenin kendi küçük animasyonu vardır (güneş döner, ay sallanır, ekran çevrilir).
- Tema değişirken tüm ekran yarım saniyede yumuşakça karışır (iOS'taki gibi). Tarayıcı desteklemiyorsa renkler yumuşakça geçer.
- Seçim `localStorage`'da saklanır; "Sistem" modunda cihaz teması değişince uygulama da değişir.
- "Hareketi azalt" ayarı açıksa geçiş anında olur.

### 1A) `<head>` içine, en üste (sayfa yüklenirken beyaz yanıp sönmesin)
```html
<script>try{var p=localStorage.getItem("theme")||"auto";document.documentElement.dataset.theme=p=="auto"?(matchMedia("(prefers-color-scheme:dark)").matches?"dark":"light"):p}catch(e){document.documentElement.dataset.theme="light"}</script>
```

### 1B) HTML (üst çubuğun sağına)
```html
<div class="tsw" id="tsw" role="group" aria-label="Tema">
  <button data-t="light" title="Açık">
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round">
      <circle cx="12" cy="12" r="4.2" fill="currentColor"/>
      <g class="sun-r">
        <path d="M12 2.5v2.2M12 19.3v2.2M2.5 12h2.2M19.3 12h2.2M5.3 5.3l1.6 1.6M17.1 17.1l1.6 1.6M5.3 18.7l1.6-1.6M17.1 6.9l1.6-1.6"/>
      </g>
    </svg>
  </button>
  <button data-t="dark" title="Koyu">
    <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <path d="M20 14.5A8.5 8.5 0 0 1 9.5 4a8.5 8.5 0 1 0 10.5 10.5z"/>
      <path class="star" d="M17 3v3M15.5 4.5h3" stroke-width="1.8"/>
      <path class="star" d="M20.5 8.5v2M19.5 9.5h2" stroke-width="1.6"/>
    </svg>
  </button>
  <button data-t="auto" title="Sistem">
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
      <rect x="3" y="4" width="18" height="12" rx="2"/>
      <path d="M8 20h8M12 16v4"/>
    </svg>
  </button>
</div>
```

### 1C) CSS
```css
:root {
  --ease: cubic-bezier(.22,.8,.3,1);
  --bg: #e9f2f1;
  --ink: #12302f;
  --mut: #5d7977;
  --line: #d3e3e1;
  --card: #fff;
  --tint: #e1f4f1;
  --soft: #f7fbfa;
  --track: #e6efee;
  --teal: #0e9488;
  --teal2: #0b766d;
  --amber: #e08a1e;
  /* sb* = sol panel */
  --sb: #d3e6e3;
  --sbink: #12302f;
  --sbc: #e8f3f1;
  --sbc2: #f6fbfa;
}

html[data-theme=dark] {
  color-scheme: dark;
  --bg: #0b1817;
  --ink: #e4f3f0;
  --mut: #8ba9a5;
  --line: #1f3a38;
  --card: #132726;
  --tint: #183634;
  --soft: #0f2120;
  --track: #21403d;
  --teal: #16a89b;
  --teal2: #4fd8c8;
  --amber: #f0a03a;
  --sb: #08130f;
  --sbink: #dff3f0;
  --sbc: #102524;
  --sbc2: #173b38;
}

body {
  background: var(--bg);
  color: var(--ink);
}

/* tüm ekranın yumuşak karışması */
::view-transition-old(root),
::view-transition-new(root) {
  animation-duration: .55s;
  animation-timing-function: cubic-bezier(.4,0,.2,1);
}

/* yedek: tarayıcı desteklemiyorsa */
html.tt *,
html.tt *:before,
html.tt *:after {
  transition: background-color .5s, color .5s, border-color .5s, fill .5s !important;
}

/* kayan vurgulu düğme */
.tsw {
  display: flex;
  gap: 2px;
  background: var(--card);
  padding: 4px;
  border-radius: 12px;
  border: 1px solid var(--line);
  position: relative;
}

.tsw:before {
  content: "";
  position: absolute;
  left: 4px;
  top: 4px;
  width: 32px;
  height: 30px;
  border-radius: 9px;
  background: var(--teal);
  box-shadow: 0 2px 8px -2px rgba(14,148,136,.6);
  transform: translateX(calc(var(--i, 0) * 34px));
  transition: transform .55s cubic-bezier(.34,1.45,.64,1); /* yaylanma */
}

.tsw button {
  width: 32px;
  height: 30px;
  border-radius: 9px;
  display: grid;
  place-items: center;
  color: var(--mut);
  position: relative;
  z-index: 1;
  border: 0;
  background: none;
  cursor: pointer;
  transition: color .3s;
}

.tsw button.on {
  color: #fff;
}

html[data-theme=dark] .tsw button.on {
  color: #04211e;
}

.tsw svg { overflow: visible; }
.sun-r { transform-origin: 12px 12px; }
.star { transform-box: fill-box; transform-origin: center; }

/* basılan simgenin kendi animasyonu */
.tsw button.pop[data-t=light] svg { animation: spinSun .9s var(--ease); }
.tsw button.pop[data-t=light] .sun-r { animation: rays .9s var(--ease); }
.tsw button.pop[data-t=dark] svg { animation: rock .9s var(--ease); }
.tsw button.pop[data-t=dark] .star { animation: tw .9s ease-in-out; }
.tsw button.pop[data-t=auto] svg { animation: flip .7s var(--ease); }

@keyframes spinSun { 0% { transform: rotate(-90deg) scale(.6); } 100% { transform: none; } }
@keyframes rays { 0% { opacity: 0; transform: scale(.3); } 60% { opacity: 1; transform: scale(1.3); } 100% { transform: none; } }
@keyframes rock { 0% { transform: rotate(-40deg) scale(.6); opacity: .3; } 100% { transform: none; opacity: 1; } }
@keyframes tw { 0%, 100% { opacity: 1; transform: scale(1); } 30% { opacity: 0; transform: scale(.2); } 60% { opacity: 1; transform: scale(1.8); } }
@keyframes flip { from { transform: rotateY(180deg); } to { transform: none; } }
```

### 1D) JS
```javascript
let theme = localStorage.getItem("theme") || "auto";
const mq = matchMedia("(prefers-color-scheme:dark)");
const eff = () => theme == "auto" ? (mq.matches ? "dark" : "light") : theme;

function paintTheme() {
  document.documentElement.dataset.theme = eff();
  const t = document.getElementById("tsw");
  t.style.setProperty("--i", ["light", "dark", "auto"].indexOf(theme)); // vurgu kutusunun yeri
  t.querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.t == theme));
}

function setTheme(t, btn) {
  theme = t;
  localStorage.setItem("theme", t);
  if (btn) {
    btn.classList.remove("pop");
    void btn.offsetWidth;
    btn.classList.add("pop");
  } // simge animasyonunu yeniden başlat
  const reduce = matchMedia("(prefers-reduced-motion:reduce)").matches;
  if (document.startViewTransition && !reduce) {
    document.startViewTransition(paintTheme); // iOS gibi ekran karışımı
  } else {
    document.documentElement.classList.add("tt");
    paintTheme();
    setTimeout(() => document.documentElement.classList.remove("tt"), 600);
  }
}

mq.addEventListener("change", () => { if (theme == "auto") paintTheme(); });
document.getElementById("tsw").onclick = e => {
  const b = e.target.closest("button");
  if (b) setTheme(b.dataset.t, b);
};
paintTheme();
```

---

## BÖLÜM 2 — İSKELET VE YERLEŞİM

```css
.app { display: grid; grid-template-columns: 272px 1fr; min-height: 100vh; }
aside { position: sticky; top: 0; height: 100vh; background: var(--sb); color: var(--sbink); } /* sol panel temaya uyar */
.top { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap; } /* solda sekmeler, sağda tema+düğmeler */

/* Algoritmalar ekranı: kaydırmasız tek ekran. <body> a "alg" sınıfı ver */
body.alg main { height: 100vh; display: flex; flex-direction: column; overflow: hidden; padding: 12px 24px 78px; }
body.alg #cards { flex: 1.7; min-height: 0; display: grid; grid-template-columns: repeat(4, 1fr); grid-template-rows: repeat(2, minmax(0, 1fr)); gap: 10px; }
body.alg .lw { flex: 1.15; min-height: 0; display: grid; grid-template-columns: 1fr 1fr 1.25fr; gap: 10px; } /* 3 panel yan yana */
.dock { position: fixed; left: 272px; right: 0; bottom: 0; padding: 0 24px 12px; } /* alttaki başlat çubuğu */
```

---

## BÖLÜM 3 — DİĞER ANİMASYONLAR (CSS)

```css
/* sayfa girişi */
.view { display: none; }
.view.on { display: block; animation: in .6s var(--ease) both; }
@keyframes in { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
.view.on .st { animation: in .6s var(--ease) both; animation-delay: calc(var(--d, 0) * 80ms); } /* style="--d:2" ile sıralı giriş */
.view.on tbody tr { animation: in .5s var(--ease) both; animation-delay: calc(var(--r, 0) * 70ms); }

/* kayan sekme vurgusu */
.tabs { display: flex; gap: 2px; background: var(--card); padding: 5px; border-radius: 14px; position: relative; }
.tab { position: relative; z-index: 1; padding: 9px 16px; border-radius: 10px; font-weight: 600; color: var(--mut); transition: color .3s; }
.tab.on { color: #fff; }
.pill { position: absolute; top: 5px; bottom: 5px; border-radius: 10px; background: var(--teal); transition: left .5s var(--ease), width .5s var(--ease); box-shadow: 0 6px 16px -6px rgba(14,148,136,.7); }

/* kart seçimi */
.card { position: relative; background: var(--card); border-radius: 18px; padding: 18px; border: 1.5px solid transparent; transition: transform .45s var(--ease), box-shadow .45s var(--ease); }
.card:hover { transform: translateY(-4px); box-shadow: 0 18px 34px -18px rgba(15,70,64,.35); }
.card.on { border-color: var(--teal); }
.ic { transition: all .4s var(--ease); }
.card.on .ic { background: var(--teal); color: #fff; transform: rotate(-6deg) scale(1.05); }
.chk { position: absolute; top: 16px; right: 16px; width: 24px; height: 24px; border-radius: 8px; border: 2px solid var(--line); transition: all .35s var(--ease); }
.chk svg { opacity: 0; transform: scale(.4); transition: all .35s var(--ease); }
.card.on .chk { background: var(--teal); border-color: var(--teal); }
.card.on .chk svg { opacity: 1; transform: none; }

/* dolan çubuk */
.bar { height: 6px; border-radius: 9px; background: var(--track); overflow: hidden; }
.bar i { display: block; height: 100%; width: 0; border-radius: 9px; background: var(--teal); transition: width 1s var(--ease); }

/* aç/kapa anahtarı */
.sw { width: 44px; height: 26px; border-radius: 99px; background: var(--line); position: relative; transition: background .4s var(--ease); }
.sw::after { content: ""; position: absolute; top: 3px; left: 3px; width: 20px; height: 20px; border-radius: 50%; background: #fff; box-shadow: 0 2px 4px rgba(0,0,0,.2); transition: transform .4s var(--ease); }
.sw.on { background: var(--teal); }
.sw.on::after { transform: translateX(18px); }

/* SVG halka grafik */
.dnw { position: relative; max-width: 200px; }
.dnw svg { width: 100%; transform: rotate(-90deg); }
.dnw circle { fill: none; stroke-width: 16; transition: stroke-dasharray 1.1s var(--ease), opacity .25s; }
.dnw .trk { stroke: var(--track); } /* boş halka rengi de temadan */
.dnw .mid { position: absolute; inset: 0; display: grid; place-content: center; text-align: center; pointer-events: none; }

/* oran şeridi ve gösterge halkası */
@keyframes grow { from { transform: scaleX(0); } }
.seg { display: flex; height: 16px; border-radius: 99px; overflow: hidden; gap: 3px; }
.seg i { display: block; transform-origin: left; animation: grow 1s var(--ease) both; }
.gw circle { fill: none; stroke-width: 14; stroke-linecap: round; }
.gw .g { stroke: var(--amber); stroke-dasharray: 339.3; animation: gau 1.6s var(--ease) both; }
@keyframes gau { from { stroke-dashoffset: 339.3; } to { stroke-dashoffset: var(--off); } } /* --off = 339.3*(1-puan/100) */

/* analiz penceresi */
.ov { position: fixed; inset: 0; z-index: 50; background: rgba(10,36,34,.72); display: flex; align-items: center; justify-content: center; opacity: 0; pointer-events: none; transition: opacity .3s; }
.ov.on { opacity: 1; pointer-events: auto; }
.scan { position: relative; height: 190px; border-radius: 14px; overflow: hidden; display: grid; grid-template-columns: repeat(8, 1fr); grid-template-rows: repeat(4, 1fr); gap: 4px; padding: 6px; background: var(--tint); }
.scan i { background: var(--card); border-radius: 6px; opacity: .55; transition: background .3s, opacity .3s; }
.scan i.hit { background: var(--teal); opacity: .9; }
.scan i.sus { background: var(--amber); opacity: 1; }
.scan::after { content: ""; position: absolute; top: 0; bottom: 0; width: 60px; left: -60px; background: linear-gradient(90deg, transparent, rgba(14,148,136,.55), transparent); border-right: 2px solid var(--teal); animation: sw 1.6s linear infinite; }
@keyframes sw { to { left: 100%; } }
.ovl li.run:before { border: 2px solid var(--teal); border-top-color: transparent; animation: rot .8s linear infinite; }
@keyframes rot { to { transform: rotate(360deg); } }

/* ayarlar paneli ve bildirim */
.drv { position: fixed; inset: 0; background: rgba(5,20,18,.5); z-index: 60; opacity: 0; pointer-events: none; transition: opacity .35s; }
.drv.on { opacity: 1; pointer-events: auto; }
.drw { position: fixed; top: 0; right: 0; bottom: 0; width: min(420px, 100%); z-index: 61; background: var(--bg); transform: translateX(105%); transition: transform .5s var(--ease); }
.drw.on { transform: none; }
.toast { position: fixed; top: 20px; right: 20px; z-index: 20; background: #0f2f2d; color: #fff; padding: 14px 18px; border-radius: 14px; transform: translateX(130%); transition: transform .6s var(--ease); }
.toast.on { transform: none; }

/* imleç ve süzülme */
.term .cur { display: inline-block; width: 8px; height: 14px; background: #aef0e8; animation: blink 1s steps(1) infinite; }
@keyframes blink { 50% { opacity: 0; } }
.empty .ic { animation: float 4s ease-in-out infinite; }
@keyframes float { 50% { transform: translateY(-8px); } }

/* hareketi azalt */
@media(prefers-reduced-motion: reduce) {
  * { animation: none !important; transition: none !important; }
}
```

---

## BÖLÜM 4 — JS YARDIMCILARI

```javascript
const $ = s => document.querySelector(s),
      $$ = s => [...document.querySelectorAll(s)];

// sekme değişince çağır
function movePill(i) {
  const b = $$('.tab')[i], p = $('.pill');
  p.style.left = b.offsetLeft + 'px';
  p.style.width = b.offsetWidth + 'px';
}

// <b data-n="230">0</b>
function countUp(el, ms = 1200) {
  const n = +el.dataset.n, t0 = performance.now();
  (function f(t) {
    const k = Math.min(1, (t - t0) / ms);
    el.textContent = Math.round(n * (1 - Math.pow(1 - k, 3)));
    if (k < 1) requestAnimationFrame(f);
  })(t0);
}

// <i data-w="70">
function fillBars() {
  setTimeout(() => $$('.bar i[data-w]').forEach(e => e.style.width = e.dataset.w + '%'), 60);
}

// <circle r="46" stroke-dasharray="0 289" data-d="UZUNLUK 289-UZUNLUK" stroke-dashoffset="-ÖNCEKİ_TOPLAM">
function animDonut() {
  $$('.dnw circle[data-d]').forEach(c => c.setAttribute('stroke-dasharray', c.dataset.d));
}

let tim;
function openScan() {
  $('#ovG').innerHTML = '<i></i>'.repeat(32);
  $('#ov').classList.add('on');
  tim = setInterval(() => {
    const c = $$('#ovG i'), e = c[Math.random() * c.length | 0];
    e.className = Math.random() < .2 ? 'sus' : 'hit';
    setTimeout(() => e.className = '', 900);
  }, 120);
}

function closeScan() {
  clearInterval(tim);
  $('#ov').classList.remove('on');
}

function typeText(el, text) {
  let i = 0;
  el.innerHTML = '<span></span><span class="cur"></span>';
  const t = setInterval(() => {
    i += 4;
    el.firstChild.textContent = text.slice(0, i);
    if (i >= text.length) clearInterval(t);
  }, 22);
}

const openDrawer = () => { $('#drw').classList.add('on'); $('#drv').classList.add('on'); },
      closeDrawer = () => { $('#drw').classList.remove('on'); $('#drv').classList.remove('on'); };

function toast(m) {
  const t = $('#toast');
  t.textContent = m;
  t.classList.add('on');
  clearTimeout(toast.h);
  toast.h = setTimeout(() => t.classList.remove('on'), 2800);
}
```

---

## Değişiklik Notları

Önceki sürüme göre değişen üç şey var:
- **Tema bölümü:** Tema değişkenlerinin koyu karşılıklarını tamamlayıp en başa aldım. Böylece yapay zekâ renklerin hangisinin değiştiğini görüyor.
- **Çubuk ve anahtar:** Çubuk ve anahtar gibi parçalarda sabit renk yerine tema değişkeni kullandım.
- **Ay simgesi:** Ay simgesine yıldızlarını da ekledim. Bu yıldızlar ay seçilince yanıp sönüyor.

> **Not:** Boş alanda gözüken koyu mavi-yeşil zeminler (analiz penceresi karartması, bildirim) iki temada da aynı kaldı. Bu bilerek böyle, çünkü ikisinde de koyu zemin üstünde beyaz yazı okunuyor.