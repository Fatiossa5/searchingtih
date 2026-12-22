# Görüş ve Öneriler Sayfası ve Kayıt Ayarları

> **Uygulamadaki durum:** Bu belge görünüm için geçerlidir. Masaüstü uygulaması Canva Sheet yerine Google Apps Script
> kullanır (`packaging/feedback_service/Code.gs`): mesaj e-posta olarak gelir, dosyalar eksiksiz ulaşır (toplam 17 MB).
> Canva Sheet notları ve kayıt ayarı uygulamada kullanılmaz.

## Arayüz Davranışları ve Özellikler

### Üst Panel
Görüş ve Öneriler sayfasındayken **"Veri Seti Yükle"** ve **"Rapor Oluştur"** düğmeleri kaybolur. Sağ üstte yalnızca tema düğmeleri, ayarlar dişlisi ve görüş simgesi kalır. Başka bir sekmeye geçince düğmeler geri gelir.

### Mesaj Kutusu
* **Dosya alanı:** Kutunun altında **"Dosya veya görsel ekle"** düğmesi vardır. Dosyayı sürükleyip kutuya bırakabilir ya da panodan yapıştırabilirsiniz (ekran görüntüsü yapıştırmak dahil). Bırakırken kutu kesikli teal çerçeveyle yanıp söner.
* **Eklenen dosyalar:** Görseller küçük önizlemeyle, diğer dosyalar simgeyle görünür. Her birinde ad, boyut ve kaldırma düğmesi vardır. En fazla **5 dosya** eklenir, her biri **10 MB**'a kadar. Sınır aşılırsa kırmızı bir uyarı çıkar.
* **Karakter sınırı:** Kalktı. Altta sadece `"23 karakter"` gibi bir sayaç vardır, 10'dan azsa yanında `"en az 10"` yazar.
* **Etiketler:** Ad ve e-posta etiketlerinden `"isteğe bağlı"` yazısı kaldırıldı.

### Önemli Notlar ve Sınırlar
> **Dosya yükleme sınırı:** Canva Sheet'e görsel ve dosya içeriği kaydedilemiyor, yalnızca metin ve sayı kaydedilebiliyor. Kullanıcı dosya eklediğinde sizin tarafınıza şu bilgiler ulaşır: **dosya adı, boyutu ve kaç dosya olduğu**. Dosyanın kendisi ulaşmaz. Bu yüzden ekran görüntüsü eklenen bir hata bildirimini görseliyle okuyamazsınız. Arayüzde bu konuda kullanıcıya bir uyarı eklenmedi; dilerseniz *"dosyalar yalnızca ad olarak iletilir"* ya da *"görseli e-posta ile gönderin"* şeklinde bir not ekleyebilirsiniz.
>
> **Karakter limiti:** Mesaj **9.500 karakteri** geçerse form `"çok uzun"` uyarısı verir, çünkü Sheet hücresi bundan fazlasını tutmaz.

## Yapay Zekâya Verilecek Talimat
Aşağıdaki iki blok görüş ve öneriler bölümünün tamamıdır. Birincisi sayfanın kendisi, ikincisi kayıt ayarıdır. Yapay zekânıza şunu da belirtin:

> *"Projedeki tema renk değişkenlerini (`--card`, `--line`, `--teal` gibi) kullan. Sayfa değiştirme işlevin `show(7)` gibi çalışıyor."*

---

## 1) Sayfa Kodu (HTML / CSS / JS)

> **Not:** `<script src="/_sdk/data_sdk.js"></script>` etiketi `<head>` içinde olmalıdır.

```html
<section class="view" id="v-gor"></section>

<style>
/* Bu bölüm şu değişkenleri bekler: --card --soft --line --mut --ink --tint --track --teal --teal2 --amber --ease */
.panel { background: var(--card); border-radius: 18px; padding: 20px; }
.panel h2 { font-size: 15px; font-weight: 800; margin-bottom: 14px; }
.btn { padding: 10px 16px; border-radius: 12px; background: var(--card); font-weight: 700; border: 1px solid var(--line); }
.fbg { display: grid; grid-template-columns: 1.5fr 1fr; gap: 14px; align-items: start; }
.fl { display: block; font-size: 12px; font-weight: 800; text-transform: uppercase; letter-spacing: .08em; color: var(--mut); margin: 18px 0 8px; }
.fl:first-child { margin-top: 0; }

.chips { display: flex; flex-wrap: wrap; gap: 8px; }
.chip { display: flex; align-items: center; gap: 8px; padding: 10px 14px; border-radius: 12px; border: 1.5px solid var(--line); background: var(--soft); font-weight: 700; color: var(--mut); transition: all .35s var(--ease); }
.chip svg { transition: transform .5s var(--ease); }
.chip:hover { border-color: var(--teal); color: var(--ink); }
.chip.on { background: var(--teal); border-color: var(--teal); color: #fff; transform: translateY(-2px); box-shadow: 0 10px 20px -12px rgba(14,148,136,.9); }
.chip.on svg { transform: rotate(-12deg) scale(1.2); }

.stars { display: flex; gap: 6px; align-items: center; }
.star1 { width: 38px; height: 38px; color: var(--line); transition: color .25s, transform .35s var(--ease); }
.star1 svg { width: 100%; height: 100%; display: block; }
.star1.hv { color: #f5c04a; transform: scale(1.12); }
.star1.on { color: var(--amber); }
.star1.pop { animation: starpop .55s var(--ease) both; animation-delay: calc(var(--k) * 70ms); }
@keyframes starpop { 0% { transform: scale(1); } 45% { transform: scale(1.5) rotate(-14deg); } 100% { transform: scale(1); } }
.rl2 { margin-left: 10px; font-weight: 700; color: var(--mut); min-height: 20px; }

.fi { width: 100%; padding: 12px 14px; border-radius: 12px; border: 1.5px solid var(--line); background: var(--soft); color: var(--ink); font: inherit; transition: border-color .3s, box-shadow .3s; }
.fi:focus { outline: 0; border-color: var(--teal); box-shadow: 0 0 0 4px rgba(14,148,136,.16); }
.two2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 18px; }

/* mesaj kutusu + dosya alanı */
.msgbox { position: relative; border: 1.5px solid var(--line); border-radius: 12px; background: var(--soft); transition: border-color .3s, box-shadow .3s; }
.msgbox:focus-within { border-color: var(--teal); box-shadow: 0 0 0 4px rgba(14,148,136,.16); }
.msgbox textarea { display: block; width: 100%; min-height: 130px; border: 0; background: transparent; color: var(--ink); font: inherit; line-height: 1.55; padding: 12px 14px; resize: vertical; outline: 0; }
.fchips { display: flex; flex-wrap: wrap; gap: 8px; padding: 0 12px; }
.fchips:not(:empty) { padding-bottom: 8px; }
.fchip { display: flex; align-items: center; gap: 8px; background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 5px 6px 5px 5px; max-width: 230px; animation: chipin .5s var(--ease) both; transition: opacity .25s, transform .25s; }
.fchip.out { opacity: 0; transform: scale(.8); }
@keyframes chipin { from { opacity: 0; transform: translateY(8px) scale(.85); } to { opacity: 1; transform: none; } }
.fth { width: 34px; height: 34px; border-radius: 8px; background: var(--tint); color: var(--teal2); display: grid; place-items: center; overflow: hidden; flex: none; }
.fth img { width: 100%; height: 100%; object-fit: cover; }
.fnm { min-width: 0; }
.fnm b { display: block; font-size: 12.5px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 130px; }
.fnm small { color: var(--mut); font-size: 11px; }
.fchip button { width: 22px; height: 22px; border-radius: 7px; color: var(--mut); font-size: 16px; line-height: 1; }
.fchip button:hover { background: var(--tint); color: var(--ink); }
.fbar { display: flex; align-items: center; gap: 10px; padding: 8px 10px; border-top: 1px dashed var(--line); flex-wrap: wrap; }
.attb { display: flex; align-items: center; gap: 7px; padding: 7px 11px; border-radius: 9px; background: var(--card); border: 1px solid var(--line); font-weight: 700; font-size: 12.5px; color: var(--teal2); transition: all .3s var(--ease); }
.attb svg { transition: transform .4s var(--ease); }
.attb:hover { border-color: var(--teal); background: var(--tint); }
.attb:hover svg { transform: rotate(-20deg); }
.fhint { flex: 1; min-width: 140px; font-size: 11.5px; color: var(--mut); }
.fcount { font-size: 12px; color: var(--mut); font-weight: 700; }
.dzo { display: none; position: absolute; inset: 0; border-radius: 12px; border: 2px dashed var(--teal); background: rgba(14,148,136,.14); place-items: center; font-weight: 800; color: var(--teal2); pointer-events: none; animation: dzp 1s ease-in-out infinite; }
.msgbox.drag .dzo { display: grid; }
@keyframes dzp { 50% { background: rgba(14,148,136,.24); } }

/* hata, gönder, teşekkür */
.shake { animation: shake .45s; }
@keyframes shake { 20%, 60% { transform: translateX(-7px); } 40%, 80% { transform: translateX(7px); } }
.err { color: #d9534f; font-weight: 700; font-size: 12.5px; min-height: 18px; margin-top: 6px; }
.sendb { display: flex; align-items: center; justify-content: center; gap: 10px; width: 100%; margin-top: 18px; padding: 15px; border-radius: 14px; background: linear-gradient(135deg, #14a89b, #0b766d); color: #fff; font-weight: 800; font-size: 15px; overflow: hidden; position: relative; transition: transform .3s var(--ease); }
.sendb:hover { transform: translateY(-2px); }
.sendb:disabled { opacity: .75; cursor: wait; transform: none; }
.sendb .pl2 { display: grid; transition: transform .8s cubic-bezier(.5,0,.8,.4), opacity .8s; }
.sendb.fly .pl2 { transform: translate(170px, -60px) rotate(20deg) scale(.6); opacity: 0; }
.sendb .sh2 { position: absolute; inset: 0; background: linear-gradient(100deg, transparent 30%, rgba(255,255,255,.28) 50%, transparent 70%); transform: translateX(-100%); }
.sendb:hover .sh2 { animation: shine .9s; }
@keyframes shine { to { transform: translateX(100%); } }
@keyframes in { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }

.okv { text-align: center; padding: 34px 10px; animation: in .6s var(--ease) both; }
.okc { width: 92px; height: 92px; margin: 0 auto 18px; position: relative; }
.okc svg { width: 100%; height: 100%; transform: rotate(-90deg); }
.okc circle { fill: none; stroke: var(--teal); stroke-width: 5; stroke-dasharray: 289; stroke-dashoffset: 289; animation: dr .8s var(--ease) .1s forwards; }
.okc path { fill: none; stroke: var(--teal); stroke-width: 6; stroke-linecap: round; stroke-linejoin: round; stroke-dasharray: 60; stroke-dashoffset: 60; animation: dr .5s var(--ease) .7s forwards; }
@keyframes dr { to { stroke-dashoffset: 0; } }
.okc i { position: absolute; left: 50%; top: 50%; width: 8px; height: 8px; border-radius: 50%; opacity: 0; animation: burst .9s var(--ease) .75s forwards; }
@keyframes burst { 0% { opacity: 1; transform: translate(-50%, -50%); } 100% { opacity: 0; transform: translate(calc(-50% + var(--x)), calc(-50% + var(--y))) scale(.4); } }
.okv h3 { font-size: 22px; margin-bottom: 6px; }
.okv p { color: var(--mut); line-height: 1.6; max-width: 380px; margin: 0 auto 18px; }

.tips { display: grid; gap: 12px; }
.tip { display: grid; grid-template-columns: 38px 1fr; gap: 12px; }
.tip .ic { width: 38px; height: 38px; border-radius: 11px; background: var(--tint); color: var(--teal2); display: grid; place-items: center; }
.tip b { display: block; margin-bottom: 2px; }
.tip span { color: var(--mut); font-size: 13px; line-height: 1.5; }

@media(max-width: 900px) { .fbg { grid-template-columns: 1fr; } }
@media(max-width: 560px) { .two2 { grid-template-columns: 1fr; } }
</style>

<script>
const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const FB_CAT = [
  ['Öneri', '<path d="M9 18h6M10 21h4M12 3a6 6 0 0 0-4 10.5c.7.7 1 1.5 1 2.5h6c0-1 .3-1.8 1-2.5A6 6 0 0 0 12 3z"/>'],
  ['Hata bildirimi', '<path d="M12 8v5M12 17h.01"/><path d="M10.3 3.9 2.4 18a2 2 0 0 0 1.7 3h15.8a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/>'],
  ['Beğendim', '<path d="M7 11v9H4v-9zM7 11l4-8a2 2 0 0 1 2 2v4h5.5a2 2 0 0 1 2 2.3l-1.2 7a2 2 0 0 1-2 1.7H7"/>'],
  ['Soru', '<circle cx="12" cy="12" r="9"/><path d="M9.5 9.5a2.5 2.5 0 1 1 3.5 2.3c-.7.4-1 1-1 1.7M12 17h.01"/>']
];
const FB_SEC = ['Genel', 'Veri Setleri', 'Basit Analiz', 'Algoritmalar', 'Sonuçlar', 'Raporlar', 'Ayarlar'];
const FB_RL = ['Çok kötü', 'Kötü', 'İdare eder', 'İyi', 'Harika'];
const STAR = '<svg viewBox="0 0 24 24" fill="currentColor" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"><path d="m12 2.8 2.8 5.8 6.3.9-4.6 4.4 1.1 6.3L12 17.2 6.4 20.2l1.1-6.3L2.9 9.5l6.3-.9z"/></svg>';
const fb = { cat: 0, rate: 0, sending: false, files: [] };
let fbInit = false;

function renderGor() {
  clearFiles();
  $('#v-gor').innerHTML = `<div class="hero"><h1>Görüş ve Öneriler</h1><p>Uygulamayı birlikte geliştirelim. Düşüncelerinizi, önerilerinizi ve karşılaştığınız sorunları bize iletin.</p></div>
<div class="fbg"><div class="panel" id="fbP"><div id="fbForm">
<label class="fl">Konu</label><div class="chips" id="fbCat">${FB_CAT.map((c, i) => `<button type="button" class="chip${i == 0 ? ' on' : ''}" data-i="${i}"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${c[1]}</svg>${c[0]}</button>`).join('')}</div>
<label class="fl">Hangi bölüm hakkında?</label><select class="fi" id="fbSec">${FB_SEC.map(x => `<option>${x}</option>`).join('')}</select>
<label class="fl">Genel memnuniyetiniz</label><div class="stars" id="fbStars">${[1, 2, 3, 4, 5].map(n => `<button type="button" class="star1" data-s="${n}" aria-label="${n} yıldız">${STAR}</button>`).join('')}<span class="rl2" id="fbRL"></span></div>
<label class="fl">Mesajınız</label><div class="msgbox" id="fbBox"><textarea id="fbMsg" placeholder="Neyi sevdiniz, neyi değiştirmek istersiniz?"></textarea><div class="fchips" id="fbFiles"></div><div class="fbar"><button type="button" class="attb" id="fbAtt"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m21 11.5-8.6 8.6a5.5 5.5 0 0 1-7.8-7.8l8.6-8.6a3.7 3.7 0 0 1 5.2 5.2l-8.6 8.6a1.8 1.8 0 0 1-2.6-2.6l7.9-7.9"/></svg>Dosya veya görsel ekle</button><span class="fhint">Sürükleyip bırakın ya da panodan yapıştırın · en fazla 5 dosya, her biri 10 MB</span><span class="fcount" id="fbC">0 karakter</span></div><input type="file" id="fbFile" multiple hidden accept="image/*,.pdf,.txt,.csv,.doc,.docx,.xls,.xlsx,.zip"><div class="dzo"><span>Dosyaları bırakın</span></div></div>
<div class="two2"><div><label class="fl">Adınız</label><input class="fi" id="fbName" maxlength="60" autocomplete="name"></div><div><label class="fl">E-posta</label><input class="fi" id="fbMail" type="email" maxlength="80" placeholder="Size dönüş yapabilmemiz için" autocomplete="email"></div></div>
<div class="err" id="fbE"></div>
<button class="sendb" id="fbSend" type="button"><span class="sh2"></span><span class="pl2"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="m22 2-7 20-4-9-9-4zM22 2 11 13"/></svg></span><span id="fbT">Gönder</span></button></div></div>
<div class="panel"><h2>Geri bildiriminiz nasıl kullanılır?</h2><div class="tips">
${[
  ['Okunur', 'Her mesaj okunur; en çok istenen öneriler önceliklendirilir.', '<path d="M4 5h16v14H4zM4 9h16"/>'],
  ['Gizli kalır', 'Mesajınız yalnızca geliştirici tarafından görülür.', '<rect x="5" y="11" width="14" height="9" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/>'],
  ['İsim ve e-posta zorunlu değil', 'Dönüş istemiyorsanız boş bırakabilirsiniz.', '<circle cx="12" cy="8" r="4"/><path d="M4 21a8 8 0 0 1 16 0"/>'],
  ['İyi bir geri bildirim', 'Ne yapmaya çalıştığınızı ve ne olduğunu yazın.', '<path d="m5 12 5 5 9-10"/>']
].map(t => `<div class="tip"><div class="ic"><svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${t[2]}</svg></div><div><b>${t[0]}</b><span>${t[1]}</span></div></div>`).join('')}</div></div></div>`;
  bindGor();
}

function bindGor() {
  $('#fbCat').onclick = e => {
    const b = e.target.closest('.chip');
    if (!b) return;
    fb.cat = +b.dataset.i;
    $$('#fbCat .chip').forEach(x => x.classList.toggle('on', x == b));
  };
  const st = $$('#fbStars .star1'), paint = n => st.forEach((x, i) => x.classList.toggle('hv', i < n));
  $('#fbStars').onmouseover = e => {
    const b = e.target.closest('.star1');
    if (b) { paint(+b.dataset.s); $('#fbRL').textContent = FB_RL[b.dataset.s - 1]; }
  };
  $('#fbStars').onmouseleave = () => { paint(0); $('#fbRL').textContent = fb.rate ? FB_RL[fb.rate - 1] : ''; };
  $('#fbStars').onclick = e => {
    const b = e.target.closest('.star1');
    if (!b) return;
    const n = +b.dataset.s;
    fb.rate = fb.rate == n ? 0 : n;
    st.forEach((x, i) => {
      x.classList.remove('pop');
      x.classList.toggle('on', i < fb.rate);
      if (i < fb.rate) { x.style.setProperty('--k', i); void x.offsetWidth; x.classList.add('pop'); }
    });
    $('#fbRL').textContent = fb.rate ? FB_RL[fb.rate - 1] : '';
  };
  $('#fbMsg').oninput = () => {
    const n = $('#fbMsg').value.length;
    $('#fbC').textContent = n + ' karakter' + (n < 10 ? ' · en az 10' : '');
    $('#fbE').textContent = '';
  };
  $('#fbAtt').onclick = () => $('#fbFile').click();
  $('#fbFile').onchange = e => { addFiles([...e.target.files]); e.target.value = ''; };
  const bx = $('#fbBox');
  let dc = 0;
  bx.addEventListener('dragenter', e => { e.preventDefault(); dc++; bx.classList.add('drag'); });
  bx.addEventListener('dragover', e => e.preventDefault());
  bx.addEventListener('dragleave', () => { if (--dc <= 0) { dc = 0; bx.classList.remove('drag'); } });
  bx.addEventListener('drop', e => { e.preventDefault(); dc = 0; bx.classList.remove('drag'); addFiles([...e.dataTransfer.files]); });
  $('#fbMsg').addEventListener('paste', e => {
    const f = [...(e.clipboardData && e.clipboardData.files || [])];
    if (f.length) { e.preventDefault(); addFiles(f); }
  });
  $('#fbFiles').onclick = e => {
    const x = e.target.closest('[data-rm]');
    if (!x) return;
    const i = +x.dataset.rm, it = fb.files[i];
    x.closest('.fchip').classList.add('out');
    setTimeout(() => { if (it.url) URL.revokeObjectURL(it.url); fb.files.splice(i, 1); drawFiles(); }, 250);
  };
  $('#fbSend').onclick = sendFb;
}

const fsz = b => b < 1024 ? b + ' B' : b < 1048576 ? (b / 1024).toFixed(0) + ' KB' : (b / 1048576).toFixed(1).replace('.', ',') + ' MB';

function addFiles(L) {
  let msg = '';
  for (const f of L) {
    if (fb.files.length >= 5) { msg = 'En fazla 5 dosya ekleyebilirsiniz.'; break; }
    if (f.size > 10485760) { msg = f.name + ' 10 MB sınırını aşıyor.'; continue; }
    if (fb.files.some(x => x.f.name == f.name && x.f.size == f.size)) continue;
    fb.files.push({ f, url: f.type.startsWith('image/') ? URL.createObjectURL(f) : '' });
  }
  $('#fbE').textContent = msg;
  drawFiles();
}

function drawFiles() {
  const w = $('#fbFiles');
  if (!w) return;
  w.innerHTML = fb.files.map((x, i) => `<div class="fchip"><span class="fth">${x.url ? `<img src="${x.url}" alt="">` : `<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/></svg>`}</span><span class="fnm"><b>${x.f.name.replace(/</g, '&lt;')}</b><small>${fsz(x.f.size)}</small></span><button type="button" data-rm="${i}" aria-label="Kaldır">×</button></div>`).join('');
}

function clearFiles() {
  fb.files.forEach(x => x.url && URL.revokeObjectURL(x.url));
  fb.files = [];
}

function fbErr(m, el) {
  $('#fbE').textContent = m;
  if (el) { el.classList.remove('shake'); void el.offsetWidth; el.classList.add('shake'); el.focus && el.focus(); }
}

async function sendFb() {
  if (fb.sending) return;
  const msg = $('#fbMsg').value.trim(), mail = $('#fbMail').value.trim();
  if (msg.length > 9500) return fbErr('Mesajınız çok uzun; lütfen biraz kısaltın.', $('#fbMsg'));
  if (msg.length < 10) return fbErr('Lütfen en az 10 karakterlik bir mesaj yazın.', $('#fbMsg'));
  if (mail && !/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(mail)) return fbErr('E-posta adresi geçerli görünmüyor.', $('#fbMail'));
  fb.sending = true;
  const b = $('#fbSend');
  b.disabled = true;
  $('#fbT').textContent = 'Gönderiliyor…';
  b.classList.add('fly');
  const rec = {
    category: FB_CAT[fb.cat][0],
    section: $('#fbSec').value,
    rating: fb.rate,
    message: msg,
    name: $('#fbName').value.trim(),
    email: mail,
    attachments: fb.files.map(x => x.f.name + ' (' + fsz(x.f.size) + ')').join('; ').slice(0, 2000),
    attachment_count: fb.files.length,
    created_at: new Date().toISOString()
  };
  let ok = true;
  try {
    if (window.dataSdk) {
      if (!fbInit) {
        const r = await window.dataSdk.init({ onDataChanged() {} });
        if (!r.isOk) throw 0;
        fbInit = true;
      }
      ok = (await window.dataSdk.create(rec)).isOk;
    } else {
      await new Promise(r => setTimeout(r, 600));
    }
  } catch (e) {
    ok = false;
  }
  await new Promise(r => setTimeout(r, 500));
  fb.sending = false;
  b.disabled = false;
  b.classList.remove('fly');
  $('#fbT').textContent = 'Gönder';
  if (!ok) return fbErr('Gönderilemedi. Lütfen biraz sonra tekrar deneyin.', b);
  const col = ['#0e9488', '#e08a1e', '#3b6ea5', '#c8587c', '#8a9a3b', '#4fd8c8'];
  $('#fbForm').innerHTML = `<div class="okv"><div class="okc"><svg viewBox="0 0 100 100"><circle cx="50" cy="50" r="46"/></svg><svg viewBox="0 0 100 100" style="position:absolute;inset:0;transform:none"><path d="M30 52 44 66 70 36"/></svg>${col.concat(col).map((c, i) => { const a = i / 12 * Math.PI * 2; return `<i style="background:${c};--x:${Math.round(Math.cos(a) * 64)}px;--y:${Math.round(Math.sin(a) * 64)}px"></i>`; }).join('')}</div><h3>Teşekkürler!</h3><p>Geri bildiriminiz bize ulaştı. Uygulamayı geliştirmemize yardımcı olduğunuz için teşekkür ederiz.</p><button class="btn" id="fbAgain">Yeni geri bildirim gönder</button></div>`;
  $('#fbAgain').onclick = () => { fb.cat = 0; fb.rate = 0; renderGor(); };
}
renderGor();
</script>
```

---

## 2) Kayıt Ayarı (JSON Şeması)

```json
{
  "persistence_enabled": true,
  "disable_read": true,
  "notifications_default": true,
  "schema": {
    "category": "string",
    "section": "string",
    "rating": "number",
    "message": "string",
    "name": "string",
    "email": "string",
    "attachments": "string",
    "attachment_count": "number",
    "created_at": "string"
  },
  "public_read": [],
  "public_write": [
    "category",
    "section",
    "rating",
    "message",
    "name",
    "email",
    "attachments",
    "attachment_count",
    "created_at"
  ]
}
```