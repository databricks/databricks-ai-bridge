const chat = document.querySelector("#chat");
const form = document.querySelector("form");
const promptBox = document.querySelector("#prompt");
const statusLine = document.querySelector("#status");
const send = document.querySelector("#send");
const newChat = document.querySelector("#new");
const storageKey = "agentbricks.claude.session";
const session = sessionStorage.getItem(storageKey) || crypto.randomUUID();
sessionStorage.setItem(storageKey, session);

newChat.onclick = () => {
  sessionStorage.removeItem(storageKey);
  location.reload();
};

function bubble(role, text) {
  const article = document.createElement("article");
  article.className = role;
  const label = document.createElement("strong");
  label.textContent = role === "user" ? "You" : "Claude";
  const content = document.createElement("p");
  content.textContent = text;
  article.append(label, content);
  chat.append(article);
  return content;
}

async function streamTurn(text, reply) {
  const response = await fetch("/api/invocations", {
    method: "POST",
    headers: {"Content-Type": "application/json", "X-Routing-Key": session},
    body: JSON.stringify({
      id: crypto.randomUUID(), session_id: session, stream: true,
      input: {messages: [{role: "user", content: text}]},
    }),
  });
  if (!response.ok || !response.body) throw new Error();
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  let receivedMessage = false;
  let completed = false;
  try {
    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      buffer += value;
      const frames = buffer.split(/\r?\n\r?\n/);
      buffer = frames.pop();
      for (const frame of frames) {
        const data = frame.split(/\r?\n/).find(line => line.startsWith("data:"));
        if (!data) continue;
        const event = JSON.parse(data.slice(5));
        if (event.type === "run.failed") {
          throw new Error("Turn failed", {cause: event.error?.type});
        }
        if (event.type === "delta") reply.textContent += event.content;
        if (event.type === "message") {
          reply.textContent = event.message.content;
          receivedMessage = true;
        }
        if (event.type === "run.completed" && receivedMessage) completed = true;
      }
      window.scrollTo(0, document.body.scrollHeight);
    }
    if (!completed) throw new Error();
  } finally {
    await reader.cancel();
  }
}

function failureMessage(type) {
  if (type === "databricks_agentkit.claude.ConversationTooLong") {
    return "This conversation is too long. Select New chat to start a new session.";
  }
  if (type === "databricks_agentkit.claude.UnsupportedRuntime") {
    return "Use an isolated Linux runtime without system Claude configuration.";
  }
  return "The turn could not finish. Check access and the app configuration.";
}

promptBox.onkeydown = event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
};

form.onsubmit = async event => {
  event.preventDefault();
  const text = promptBox.value.trim();
  if (!text || send.disabled) return;
  document.querySelector("#intro")?.remove();
  send.disabled = newChat.disabled = true;
  promptBox.value = "";
  bubble("user", text);
  const reply = bubble("assistant", "");
  statusLine.textContent = "Responding…";
  try {
    await streamTurn(text, reply);
    statusLine.textContent = "Ready";
  } catch (error) {
    reply.textContent = failureMessage(error?.cause);
    statusLine.textContent = "Failed";
    window.scrollTo(0, document.body.scrollHeight);
  } finally {
    send.disabled = newChat.disabled = false;
    promptBox.focus();
  }
};
