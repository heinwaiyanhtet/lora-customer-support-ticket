const get = id => document.getElementById(id);
const ticket = get("ticket");
let busy = false;
const intents = {
  change_pin: ["Change PIN", "The customer wants to set a different card PIN."],
  declined_card_payment: ["Declined card payment", "The customer reports a declined card purchase."],
  failed_transfer: ["Failed transfer", "The customer reports an unsuccessful bank transfer."],
  lost_or_stolen_card: ["Lost or stolen card", "The customer reports a missing physical bank card."],
  request_refund: ["Refund request", "The customer wants money back for a purchase."],
  out_of_scope: ["Outside supported intents", "This request falls outside the five banking intents. A support agent can review it."],
  needs_clarification: ["More detail needed", "Ask the customer what they tried to do and what happened."]
};
function show(title, detail, label = "") {
  get("outcome").textContent = title;
  get("detail").textContent = detail;
  get("label").textContent = label;
  get("label").hidden = !label;
}
function sync() {
  const n = ticket.value.length;
  get("count").textContent = n + (n === 1 ? " character" : " characters");
  get("submit").disabled = busy || !ticket.value.trim();
}
function edited() {
  sync();
  show("Awaiting ticket", "Submit a message to see its predicted intent.");
}
async function health() {
  try {
    const response = await fetch("/health");
    if (!response.ok) throw new Error();
    const data = await response.json();
    get("status").textContent = "Model ready";
    get("status").classList.add("ready");
    get("version").textContent = data.model_version;
  } catch {
    get("status").textContent = "Model unavailable";
    get("status").classList.remove("ready");
  }
}
ticket.addEventListener("input", edited);
const samples = document.querySelectorAll(".sample");
for (const sample of samples) {
  sample.addEventListener("click", () => {
    ticket.value = sample.querySelector("span").textContent;
    edited();
    ticket.focus();
  });
}
get("form").addEventListener("submit", async event => {
  event.preventDefault();
  if (busy || !ticket.value.trim()) return;
  busy = true;
  ticket.readOnly = true;
  for (const sample of samples) sample.disabled = true;
  sync();
  get("submit").textContent = "Classifying…";
  show("Classifying…", "Waiting for the local model.");
  try {
    const response = await fetch("/classify", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({text: ticket.value.trim()})
    });
    if (!response.ok) throw new Error();
    const result = await response.json();
    const [title, detail] = intents[result.label];
    show(title, detail, result.label);
    get("version").textContent = result.model_version;
  } catch {
    show("Classification unavailable", "Your message is still in the editor. Try again.");
  } finally {
    busy = false;
    ticket.readOnly = false;
    for (const sample of samples) sample.disabled = false;
    get("submit").textContent = "Classify ticket";
    sync();
  }
});
sync();
health();
