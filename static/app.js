const form = $("#form"), field = form.elements.url;
let asked = "http://allegrolokalnie.pl-2137895823.cfd", turn = 0;
const safe = s => s.replace(/[&<>"]/g, c => `&#${c.charCodeAt()};`);

async function check(url) {
  const mine = ++turn;
  asked = url; field.value = url;
  let r;
  try { r = await api("api/predict", { url }); } catch { r = { answer: "error" }; }
  if (mine !== turn) return;
  $("#browser").className = "browser " + r.answer;
  $("#icon").textContent = { phishing: "✕", unsure: "!", ordinary: "✓", error: "?" }[r.answer];
  $("#answer").textContent = t(r.answer);
  if (r.answer === "error") { $("#letters").textContent = ""; $("#why").textContent = t("error_help"); return; }
  const last = r.text.endsWith("/") ? r.text.length - 1 : r.text.length, red = r.answer !== "ordinary"; // letters are marked only when something is wrong
  $("#letters").innerHTML = [...r.text.slice(0, last)].map((c, i) => `<span style="--h:${red ? r.heat[i] : 0}">${safe(c)}</span>`).join("");
  $("#why").innerHTML = t(r.inside ? "inside" : r.site ? "famous" : "unknown", { site: `<b>${safe(r.site ?? r.host)}</b>`, place: num(r.place ?? 0) });
}

form.onsubmit = e => { e.preventDefault(); if (field.value.trim()) check(field.value.trim()); };
field.onpaste = () => setTimeout(() => form.requestSubmit());
field.onfocus = () => field.select();
$(".try").onclick = e => e.target.dataset.url && check(e.target.dataset.url);
start(() => check(asked));
