const form = document.querySelector("#chat-form");
const input = document.querySelector("#message-input");
const messages = document.querySelector("#messages");
const sendButton = document.querySelector("#send-button");
const suggestions = document.querySelector("#suggestions");
const history = [];
const apiBaseUrl = (window.FINANCIAL_API_BASE_URL || "").replace(/\/+$/, "");

function appendInlineMarkdown(parent, text) {
  const pattern = /(\*\*.+?\*\*|__.+?__|`[^`\n]+`|\*[^*\n]+\*|_[^_\n]+_)/g;
  let cursor = 0;

  for (const match of text.matchAll(pattern)) {
    parent.append(document.createTextNode(text.slice(cursor, match.index)));

    const token = match[0];
    const marker = token.startsWith("**") || token.startsWith("__")
      ? token.slice(0, 2)
      : token[0];
    const tag = marker === "`"
      ? "code"
      : marker.length === 2
        ? "strong"
        : "em";
    const element = document.createElement(tag);
    const content = token.slice(marker.length, -marker.length);
    if (tag === "code") {
      element.textContent = content;
    } else {
      appendInlineMarkdown(element, content);
    }
    parent.append(element);
    cursor = match.index + token.length;
  }

  parent.append(document.createTextNode(text.slice(cursor)));
}

function renderMarkdown(container, markdown) {
  const lines = String(markdown).replace(/\r\n?/g, "\n").split("\n");
  let paragraphLines = [];
  let listElement = null;
  let listTag = "";

  function flushParagraph() {
    if (!paragraphLines.length) return;
    const paragraph = document.createElement("p");
    appendInlineMarkdown(paragraph, paragraphLines.join(" "));
    container.append(paragraph);
    paragraphLines = [];
  }

  for (const line of lines) {
    if (!line.trim()) {
      flushParagraph();
      listElement = null;
      listTag = "";
      continue;
    }

    const heading = line.match(/^(#{1,4})\s+(.+)$/);
    if (heading) {
      flushParagraph();
      listElement = null;
      listTag = "";
      const element = document.createElement(`h${heading[1].length}`);
      appendInlineMarkdown(element, heading[2]);
      container.append(element);
      continue;
    }

    const item = line.match(/^\s*(?:([-+*])|(\d+)\.)\s+(.+)$/);
    if (item) {
      flushParagraph();
      const nextTag = item[2] ? "ol" : "ul";
      if (nextTag !== listTag) {
        listElement = document.createElement(nextTag);
        container.append(listElement);
        listTag = nextTag;
      }
      const listItem = document.createElement("li");
      appendInlineMarkdown(listItem, item[3]);
      listElement.append(listItem);
      continue;
    }

    listElement = null;
    listTag = "";
    paragraphLines.push(line.trim());
  }

  flushParagraph();
}

function appendMessage(role, text, sources = [], isError = false) {
  const article = document.createElement("article");
  article.className = `message ${role === "user" ? "user-message" : "assistant-message"}`;
  if (isError) article.classList.add("error-message");

  const label = document.createElement("div");
  label.className = "message-label";
  label.textContent = role === "user" ? "You" : "Assistant";

  const content = document.createElement("div");
  content.className = "message-content";
  if (role === "assistant" && !isError) {
    renderMarkdown(content, text);
  } else {
    const paragraph = document.createElement("p");
    paragraph.textContent = text;
    content.append(paragraph);
  }
  article.append(label, content);

  if (sources.length) {
    const list = document.createElement("ul");
    list.className = "sources";
    for (const source of sources) {
      const item = document.createElement("li");
      const figure = source.figure_id ? ` (${source.figure_id})` : "";
      item.textContent = `${source.source}, page ${source.page}${figure}`;
      list.append(item);
    }
    article.append(list);
  }

  messages.append(article);
  messages.scrollTop = messages.scrollHeight;
  return article;
}

async function sendMessage(text) {
  const userText = text.trim();
  if (!userText || sendButton.disabled) return;

  suggestions.hidden = true;
  appendMessage("user", userText);
  input.value = "";
  sendButton.disabled = true;
  sendButton.textContent = "Thinking...";
  const loadingMessage = appendMessage("assistant", "Searching the guides and preparing a response...");

  try {
    const response = await fetch(`${apiBaseUrl}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: userText, history: history.slice(-12) }),
    });
    const payload = await response.json();
    loadingMessage.remove();

    if (!response.ok) {
      appendMessage("assistant", payload.error || "The assistant could not complete that request.", [], true);
      return;
    }

    appendMessage("assistant", payload.answer, payload.sources || []);
    history.push(
      { role: "user", content: userText },
      { role: "assistant", content: payload.answer },
    );
    if (history.length > 12) history.splice(0, history.length - 12);
  } catch {
    loadingMessage.remove();
    appendMessage("assistant", "Could not connect to the assistant. Check the local server and try again.", [], true);
  } finally {
    sendButton.disabled = false;
    sendButton.textContent = "Send";
    input.focus();
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  sendMessage(input.value);
});

suggestions.addEventListener("click", (event) => {
  const button = event.target.closest(".suggestion");
  if (button) sendMessage(button.textContent);
});

document.querySelector("#new-chat").addEventListener("click", () => {
  history.length = 0;
  messages.replaceChildren();
  suggestions.hidden = false;
  appendMessage(
    "assistant",
    "Hi. Ask me about managing debt, credit reports, or credit-building. I can also help with basic calculations.",
  );
  input.focus();
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});
