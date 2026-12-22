/**
 * Mailbox of the feedback page: receives a message from Searchingtih and e-mails it to the owner of this script.
 *
 * Kurulum (bir kez, mesajların geleceği Google hesabında):
 *   1. https://script.google.com -> "Yeni proje". Code.gs içindeki her şeyi silip bu dosyanın tamamını yapıştırın,
 *      Ctrl+S ile kaydedin.
 *   2. Sağ üstte "Dağıt" -> "Yeni dağıtım" -> dişli simgesi -> "Web uygulaması". Yürüten: "Ben"; Erişimi olanlar:
 *      "Herkes" -> "Dağıt".
 *   3. "Erişime izin ver" -> hesabınız. "Google bu uygulamayı doğrulamadı" uyarısı kendi betiğiniz için normaldir:
 *      "Gelişmiş" -> "... projesine git" -> "İzin ver".
 *   4. "Web uygulaması" adresini (/exec ile biter) searchingtih/gui/feedback.py içine yazın, uygulamayı derleyin:
 *      FEEDBACK_URL = "https://script.google.com/macros/s/.../exec"
 *   5. Uygulamadan bir deneme mesajı gönderin; gelen kutusuna ve spam klasörüne bakın.
 *   Bu dosya değişirse: "Dağıt" -> "Dağıtımları yönet" -> kalem -> Sürüm: "Yeni sürüm" (adres aynı kalır).
 *
 * Set-up in English: new project at script.google.com, paste this file, Deploy -> New deployment -> Web app
 * (Execute as: Me, Who has access: Anyone), allow access, copy the /exec URL into FEEDBACK_URL, send a test message.
 *
 * The owner's address is not in this file, in the application or in any answer. But whoever gets a reply by e-mail
 * sees the address it was sent from. Anyone can write to this URL: treat links and attachments with care.
 */

var MAX_TEXT = 9500;            // the same limits as in searchingtih/gui/feedback.py
var MAX_FILES = 5;
var MAX_FILE_BYTES = 10 * 1024 * 1024;
var MAX_TOTAL_BYTES = 17 * 1024 * 1024;
var MAX_PER_HOUR = 30;          // the URL is public: a flood must not fill the mailbox ...
var MAX_PER_DAY = 60;           // ... or use up the account's daily number of e-mails

function doPost(e) {
  try {
    return answer(receive(JSON.parse(e.postData.contents)));
  } catch (error) {
    console.error(error);
    return answer(false);
  }
}

/** Checks the message and sends it; false if it is refused. */
function receive(data) {
  var message = text(data.message, 2 * MAX_TEXT + 1).trim();
  var length = message.replace(/[\uD800-\uDBFF][\uDC00-\uDFFF]/g, ' ').length;   // an emoji counts once, as in the application
  var attached = Array.isArray(data.files) ? data.files : [];
  if (length < 10 || length > MAX_TEXT || attached.length > MAX_FILES) return false;
  var sizes = attached.map(function (file) { return decodedSize(String(file.data)); });
  var total = sizes.reduce(function (sum, size) { return sum + size; }, 0);
  if (Math.max.apply(null, sizes.concat(0)) > MAX_FILE_BYTES || total > MAX_TOTAL_BYTES || !mayPass()) return false;
  var files = attached.map(function (file) {
    return Utilities.newBlob(Utilities.base64Decode(String(file.data)),
                             line(file.type, 100) || 'application/octet-stream', line(file.name, 200) || 'file');
  });
  var name = line(data.name, 60), email = line(data.email, 80);
  var facts = [['Konu', line(data.category, 60)], ['Bölüm', line(data.section, 60)],
               ['Memnuniyet', line(data.rating, 60)], ['Ad', name], ['E-posta', email],
               ['Dosya sayısı', files.length || ''], ['Sürüm', line(data.version, 20)]]
    .filter(function (fact) { return fact[1]; })
    .map(function (fact) { return fact[0] + ': ' + fact[1]; });
  var mail = {
    to: Session.getEffectiveUser().getEmail(),
    subject: 'Searchingtih: ' + line(data.category, 60) + ' · ' + line(data.section, 60),
    body: message + '\n\n—\n' + facts.join('\n'),
    name: 'Searchingtih',
    attachments: files
  };
  if (/^[^\s@,;<>]+@[^\s@,;<>]+\.[^\s@,;<>]+$/.test(email)) mail.replyTo = email;    // "Reply" goes to the user
  MailApp.sendEmail(mail);
  return true;
}

/** Bytes in a base64 text, without decoding it. */
function decodedSize(data) {
  return data.length * 3 / 4 - (data.slice(-2).split('=').length - 1);
}

/** At most MAX_PER_HOUR messages an hour and MAX_PER_DAY a day. */
function mayPass() {
  var lock = LockService.getScriptLock();
  lock.waitLock(10000);
  try {
    var store = PropertiesService.getScriptProperties();
    var hour = Math.floor(Date.now() / 3600000), day = Math.floor(hour / 24);
    var last = JSON.parse(store.getProperty('count') || '{}');
    var count = { hour: hour, inHour: last.hour === hour ? last.inHour + 1 : 1,
                  day: day, inDay: last.day === day ? last.inDay + 1 : 1 };
    if (count.inHour > MAX_PER_HOUR || count.inDay > MAX_PER_DAY) return false;
    store.setProperty('count', JSON.stringify(count));
    return true;
  } finally {
    lock.releaseLock();
  }
}

function text(value, limit) {
  return (value === undefined || value === null ? '' : String(value)).slice(0, limit);
}

/** One line of text (no line breaks in the subject or in names). */
function line(value, limit) {
  return text(value, limit).replace(/[\u0000-\u001f\u007f\u2028\u2029]+/g, ' ').trim();
}

function answer(ok) {
  return ContentService.createTextOutput(JSON.stringify({ ok: ok })).setMimeType(ContentService.MimeType.JSON);
}
