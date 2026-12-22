# PRE 2.0 Web GUI

A local AI operating system for macOS, Windows, and Linux. 82 tools, autonomous background agents, multi-model routing, calibrated self-knowledge, knowledge graph, desktop automation, document intelligence, voice interface, 17 enterprise integrations, event-driven triggers, self-architecting virtual tools, relevance-ranked memory, and a full management GUI — all running on your hardware with zero cloud dependency. Optionally connect any OpenAI-compatible API, Azure AI Foundry, or Anthropic endpoint for cloud inference.

PRE is not a chatbot with a few tools bolted on. It is a **vertically integrated AI platform** that controls your desktop, reads your email, searches your documents semantically, reacts to file changes, speaks and listens, records and replays workflows, schedules autonomous tasks, runs background agents that survive sleep and reboot, learns from its own performance, and connects to every enterprise tool your team uses — through a single conversational interface backed by Google Gemma 4 26B running locally at ~73 tokens/second.

---

## What Sets PRE Apart

| Capability | What It Means |
|-----------|---------------|
| **Data sovereignty** | Every token, prompt, screenshot, and tool result stays on your machine. Nothing leaves. ITAR-safe, HIPAA-compatible, zero exposure. |
| **Background agents** | Fire-and-forget autonomous agents that run multi-hour tasks, checkpoint every tool turn, and survive sleep/hibernate/reboot. No other local agent offers this. *(2.0)* |
| **Multi-model routing** | Classify messages by complexity, route to fast (`pre-gemma4-fast`, ~140 tok/s) / standard / frontier models automatically. *(2.0)* |
| **Dual inference backend** | Ollama or llama.cpp server — installer auto-selects the best backend for your GPU. NVIDIA gets llama.cpp (Flash Attention + grammar); Apple Silicon gets Ollama. |
| **Parallel inference** | 2-slot inference queue: user chat gets priority, background agents run in a secondary slot without blocking. No more waiting for cron jobs to finish. |
| **Self-knowledge** | Calibrated confidence across 12 tool categories. PRE knows where it excels and where to be careful — injected into every system prompt. *(2.0)* |
| **Knowledge graph** | Entity-relationship graph over memory — extracts people, projects, tools, and concepts from conversations; graph traversal surfaces connections flat search misses. *(2.0)* |
| **Runtime self-awareness** | Every prompt includes operational state: confidence scores, agent counts, trigger status, memory/graph stats. The model always knows what it has. *(2.0)* |
| **Training data export** | Export session history as ChatML/Alpaca/ShareGPT/DPO fine-tuning data. Train a personal LoRA from your own workflows. *(2.0)* |
| **Desktop automation** | Computer Use + Workflow recording: PRE reads an app's buttons, fields and menus and operates it by name (vision fallback for anything else). Record actions, replay on demand. |
| **Document intelligence** | Local RAG indexes your files and searches by meaning, not keywords. Powered by `nomic-embed-text` embeddings. |
| **Voice interface** | Hold-to-record microphone in the GUI. Whisper transcribes locally; TTS speaks responses (macOS `say` / Windows SAPI). No audio leaves your machine. |
| **Event-driven triggers** | File watchers, webhooks, and polling monitors that fire prompts automatically. PRE reacts to your environment without being asked. |
| **Enterprise integrations** | 17 services (Jira, Confluence, ServiceNow, SharePoint, Slack, Linear, Zoom, Figma, Asana, Gmail, Drive, GitHub, Smartsheet, Dynamics 365, Telegram, Brave, Wolfram) in one interface. |
| **Autonomous scheduling** | Cron jobs run server-side — daily briefings, monitoring, reports — even when you're not at the computer. |
| **Persistent memory** | Auto-extracted from conversations, age-tracked, relevance-ranked via embeddings. PRE gets smarter over weeks and months. |
| **Self-architecting tools** | Create reusable parameterized tools at runtime from prompt templates, recorded workflows, or multi-step chains. PRE extends its own capabilities. |
| **Live artifacts** | HTML dashboards that auto-refresh with real-time data — calendar, email, system stats, reminders — no manual updates. |
| **Parallel sub-agents** | Spawn multiple research agents that run concurrently, each with their own session and tools. Results collected and synthesized automatically. |
| **Background process monitor** | Start long-running commands (builds, servers, watchers), check their output periodically, and stop them when done — without blocking the conversation. |
| **Zero marginal cost** | No API pricing, no rate limits, no seat fees. Every prompt, every scheduled job, every background agent — free. |
| **MCP server** | Frontier models (Claude, Codex, Gemini) can delegate execution-heavy tasks to PRE, saving thousands in API tokens. |
| **Full GUI management** | Sidebar panels for triggers, RAG indexes, workflows, memory, cron jobs, agent feed, and settings — everything is visual, not just CLI. |

---

## Quick Start

### macOS

```bash
./install.sh           # Interactive — prompts for optional steps
./install.sh --yes     # Non-interactive — accepts all defaults
```

The `pre-launch` command also starts the web GUI automatically in the background when you launch the CLI. `pre-web --open` starts only the Web GUI and opens the browser (`pre-web --status`, `pre-web --stop`). The installer also puts **PRE Desktop** and **PRE Terminal** in `~/Applications` (see [App icons](#app-icons)).

### Windows

**Easiest:** Double-click `install.cmd` in the repo root. This handles execution policy automatically.

**From a terminal:**
```powershell
powershell -ExecutionPolicy Bypass -File install.ps1       # Interactive
powershell -ExecutionPolicy Bypass -File install.ps1 -Yes  # Non-interactive
```

Then launch by double-clicking `Launch PRE.cmd`, or with `powershell -File web\pre-server.ps1 -open`. For a chat prompt in the terminal instead of the browser, run `"PRE CLI.cmd"` from the repo root. The installer also adds **PRE** and **PRE Terminal** to the Start menu (see [App icons](#app-icons)).

### Linux

```bash
./install-linux.sh     # Interactive — prompts for optional steps
```

The installer detects your distro (apt/dnf/pacman), checks NVIDIA VRAM, installs Ollama and Node.js, pulls models, and optionally sets up GNOME PIM integration, desktop automation, voice tools, and systemd autostart.

Then launch with `pre-web --open` (starts the server and opens the browser; `pre-web --status`, `pre-web --stop`). For a chat prompt in the terminal instead of the browser, run `pre-cli` (the installer puts `pre-web`, `pre-cli` and `pre-computer` in `~/.local/bin`).

### App icons

Each installer adds an icon that **opens PRE, or switches to it**: PRE is started if it is not running, and a window that is already open comes to the front. A second icon opens the terminal chat.

| System | Where | What opens |
|--------|-------|------------|
| macOS | `~/Applications`: **PRE Desktop**, **PRE Terminal** | A native window; Terminal with the CLI |
| Windows | Start menu > PRE: **PRE**, **PRE Terminal** (and **PRE** on the desktop) | An app window of Chrome, Edge, Brave or Chromium; a console with the terminal chat |
| Linux | App launcher: **PRE**, **PRE Terminal** | The same app window; a terminal with the terminal chat |

The icons run `pre-open.js` (`src/app-launcher.js`): `node pre-open.js [gui|terminal] [--browser] [--plan]`. The app window keeps its own browser profile in `~/.pre/app-window`. Settings: `PRE_OPEN=browser` (always the default browser), `PRE_APP_BROWSER` (which browser), `PRE_APP_BROWSER_ARGS`, `PRE_OPEN_WAIT_MS` (how long to wait for the server, default 90000). When the server cannot start, the reason its start script gives is shown in a message box. To add or remove the icons by hand: `bash launchers/install-launchers.sh [--uninstall]`, or on Windows `powershell -ExecutionPolicy Bypass -File launchers\install-launchers.ps1 [-Uninstall] [-NoDesktop]`. The page also has a web app manifest, so Chrome and Edge offer to install PRE from the address bar. What has been tested where is in the main README.

### Where the model runs

All three installers ask this once, before anything is downloaded: **Ollama** (Gemma 4 on this machine, the default), **llama.cpp** (the same model through `llama-server`, which PRE starts itself), **LM Studio** (a model you already have there), or **an API endpoint** (OpenAI-compatible, Azure, or Anthropic). The last two need no GPU and no model download.

| | macOS / Linux | Windows |
|---|---|---|
| Ollama | `--ollama` | *(default)* |
| llama.cpp | `--llamacpp` | `-LlamaCpp` |
| LM Studio | `--lmstudio` | `-LMStudio` |
| API endpoint | `--endpoint URL` `[--endpoint-type openai\|azure\|anthropic]` `[--endpoint-model NAME]` `[--endpoint-api-version V]` `[--endpoint-context TOKENS]` | `-Endpoint URL` `[-EndpointType …]` `[-EndpointModel NAME]` `[-EndpointApiVersion V]` `[-EndpointContext TOKENS]` |

The API key is typed at a hidden prompt, or read from the environment variable `PRE_PROVIDER_API_KEY` (for `--yes` / `-Yes` installs). It is never taken from the command line. The installer sends one test request and saves the result in `~/.pre/connections.json`; a second run keeps it.

Two small programs do this work and need nothing but Node.js, so they run before `npm install`:

- `web/setup-provider.js` — asks the endpoint questions, tests the answer, writes the provider settings. Also `--show` (what is in use, and its context window), `--current` (the same as one JSON line), `--use ollama` (back to PRE's own model; the endpoint settings are kept).
- `web/llamacpp-release.js` — picks the llama.cpp files for a Windows or Linux machine (CPU or CUDA build, plus the CUDA runtime package that must match it, checked against the NVIDIA driver version). `PRE_LLAMACPP_RELEASES_URL` points it at a mirror of the release list. macOS installs llama.cpp with Homebrew.

With the llama.cpp choice the PRE server starts `llama-server` when it starts and stops it when it stops (`PRE_LLAMACPP_AUTOSTART=0` turns that off). If llama.cpp cannot be installed or does not start on the machine, the installer says why and uses Ollama.

**Context window.** PRE shows and budgets against the model's real window: read from the endpoint, LM Studio or `llama-server` when PRE starts (and again when the provider is changed in Settings), from `~/.pre/context` for the Ollama model. `GET /api/status` reports it as `model_ctx` with `model_ctx_source`: `server` (the model server said so), `ollama` (`~/.pre/context`), `settings` (a size you entered), `remembered` (what the server said last time), `known-model` or `default` (a fallback until the server answers).

### Manual (any platform)

```bash
cd web && npm install   # First time only
node server.js          # http://localhost:7749
```

## Features

- **Computer Use** — operates any desktop app on macOS, Windows and Linux by its named buttons, fields and menus (accessibility APIs), with risky steps confirmed first, a Live View of what it is doing, and the screenshot + mouse/keyboard loop as fallback
- **Checkride** — rates the model you are running on your own past work: replays moments from your sessions (nothing is run; recorded results stand in for the tools), scores the step it takes against the step you accepted, and keeps every correction you gave as a test. See [Checkride](#checkride)
- **Real-time streaming** via WebSocket — tokens appear as the model generates them
- **Full tool execution** — 82 tools run server-side with multi-turn agentic loop (up to 35 tool calls per prompt)
- **Local image generation** — ComfyUI + Stable Diffusion XL on Apple Silicon GPU, inline image preview in chat
- **Auto-start at login** — optional auto-start keeps the web GUI running in the background (macOS LaunchAgent / Windows Startup folder); toggle from Settings
- **Local RAG** — index directories and search by meaning using `nomic-embed-text` embeddings; incremental re-indexing, paragraph-aware chunking
- **Event-driven triggers** — file watchers, webhooks, and polling monitors that fire prompts automatically when things change
- **Self-architecting virtual tools** — create reusable parameterized tools at runtime from prompt templates, recorded workflows, or multi-step tool chains
- **Relevance-ranked memory** — embedding-based semantic ranking ensures the most relevant memories and experiences are injected into context, not just the most recent
- **Graceful cancellation** — Stop button immediately cancels hung tool execution via abort signals; 30-second HTTP timeouts prevent indefinite hangs on cloud API calls
- **Voice interface** — speech-to-text via local Whisper, text-to-speech via macOS `say` or Windows SAPI; all audio stays on your machine
- **Workflow capture and replay** — record Computer Use action sequences and replay them at configurable speed
- **Live artifacts** — HTML dashboards that auto-refresh with real-time data from Calendar, Mail, Reminders, and system stats via built-in `/api/live/*` endpoints
- **Parallel sub-agents** — spawn multiple research agents that run concurrently via `Promise.all`; tool execution (web fetches, file reads) runs in parallel
- **Background agents** *(2.0)* — fire-and-forget autonomous agents that run long tasks with GPU-serialized queue, turn-level checkpointing, and sleep/reboot recovery via Smart Interrupt
- **Dual inference backend** — Ollama (default) or llama.cpp server (Flash Attention + GBNF grammar constraints for NVIDIA GPUs); installer auto-selects based on hardware
- **Structured output repair** — JSON Schema-constrained 4th-level fallback for malformed tool call arguments via Ollama `format` parameter; near-zero tool call failures
- **Parallel inference** — 2-slot inference queue with user priority; background agents and cron jobs run in a secondary slot without blocking user chat (when RAM headroom ≥16 GB)
- **Prefix cache stabilization** — system prompt split into stable prefix (identity, rules) and dynamic suffix (memory, date, cwd) so the KV cache prefix survives across requests
- **Multi-model router** *(2.0)* — classify messages by complexity and route to fast/standard/frontier model tiers automatically; default fast model is `pre-gemma4-fast` (Gemma 4 E2B, ~140 tok/s, thinking disabled)
- **Calibrated self-knowledge** *(2.0)* — tracks tool outcomes across 12 categories, computes confidence scores, injects strengths/weaknesses into system prompt
- **Knowledge graph** *(2.0)* — entity-relationship graph over memory with LLM-powered extraction, typed edges (works_on, uses, depends_on, etc.), graph traversal queries, and embedding-based context injection — surfaces connections flat search would miss
- **Runtime self-awareness** *(2.0)* — every system prompt includes a `<self_awareness>` block with confidence scores, active agent/trigger/cron counts, memory/experience/graph stats, and router state — the model always knows what it has
- **Training data export** *(2.0)* — export session history as ChatML/Alpaca/ShareGPT/DPO fine-tuning data with quality filtering
- **Progressive skill intelligence** *(2.0)* — auto-discovers reusable skill patterns from tool chains, generates behavioral guidance (decision trees, failure handling, quality criteria), tracks effectiveness, and injects guidance proportional to relevance (full instructions for strong matches, one-liners for partial)
- **Agent Feed panel** *(2.0)* — unified view of all agent activity (cron, triggers, sub-agents, background agents) with status badges, cancel buttons, and session links
- **Background process monitor** — start, read output from, and stop long-running commands without blocking the conversation
- **Argus companion** — an interactive session observer that watches PRE work, diagnoses errors with actionable fixes, relates observations to your stated goal, and supports reply-to-reaction micro-conversations
- **Auto-sized context window** — the installer detects available memory headroom (RAM minus model size) and sets the optimal context window (8K–128K); no manual tuning needed
- **Shared sessions** — same JSONL format as CLI, fully interchangeable
- **Projects** — group related sessions into collapsible project folders with drag-and-drop
- **Connections GUI** — configure all integrations from Settings (gear icon in sidebar)
- **Persistent memory** — file-based memory system with auto-extraction, age annotations, and a GUI browser
- **Two themes** — Dark and Light
- **Calendas Plus typography** — serif display font for headings
- **Thinking indicator** — animated bouncing dots during model's first-token latency
- **Tool confirmation dialogs** — dangerous tools require approval
- **Context tracking** — live context window usage bar
- **Auto-generated titles** — sessions are named from the first message
- **Responsive** — three-panel desktop, hamburger drawer on mobile

## Native App Integrations (Zero Config)

These tools work immediately with no setup — they use native platform APIs and whatever accounts you've already configured. No OAuth flows, no API keys, no developer console.

| Tool | macOS | Windows | Linux | Actions |
|------|-------|---------|-------|---------|
| **Mail** | Mail.app (AppleScript) | Outlook COM | — | Send, draft, search, read, list recent, list mailboxes, list accounts |
| **Calendar** | Calendar.app (EventKit/Swift) | Outlook COM | GNOME EDS | Today's events, this week, list events by range, create events, search, list calendars, delete events |
| **Contacts** | Contacts.app (AppleScript) | Outlook COM | GNOME EDS | Search by name/org, read full contact details, list groups, count |
| **Reminders** | Reminders.app (EventKit/Swift) | Outlook Tasks COM | GNOME EDS | Add, list, complete, search, list lists, delete |
| **Notes** | Notes.app (AppleScript) | Local markdown (`~/.pre/notes/`) | Local markdown (`~/.pre/notes/`) | Search (title + content), read, create, list recent, list folders |
| **Spotlight** | mdfind | Windows Search | locate / find | Full-text search across entire machine, find files by type, file metadata preview |

On macOS, these work with **any email/calendar provider** — iCloud, Gmail, Exchange, Outlook, Yahoo — whatever is configured in System Settings. On Windows, mail/calendar/contacts/tasks require Outlook installed; notes use portable local markdown files. On Linux, calendar/contacts/reminders use GNOME Evolution Data Server (install `evolution-data-server`); mail is not available (no universal Linux mail API). Just ask PRE to check your calendar or send an email.

> "What's on my calendar today?"

> "Remind me to review the Q3 report on Friday"

> "Search my notes for anything about the API migration"

> "Find all PDFs in my Documents folder about Azure"

> "Search my contacts for someone at Acme Corp"

The Calendar and Reminders tools use compiled EventKit binaries for fast queries (~50ms), even across many calendars/lists. Binaries are compiled on first use and cached at `/tmp/pre-cal-events` and `/tmp/pre-reminders`. Spotlight uses `mdfind` directly — the same engine behind Cmd+Space.

**Note:** macOS will prompt for Automation permissions on first use (allow Terminal to control Mail/Calendar/Contacts/Notes/Reminders). This is a one-time approval. Sending email and deleting reminders require user confirmation in the chat.

For advanced email features (threading, labels, batch operations, Drive/Docs), the Google OAuth integration is still available as an optional upgrade in Settings.

---

## Cloud Integrations

All cloud integrations are configured through the Settings panel (gear icon in sidebar footer). Credentials are stored in `~/.pre/connections.json` and never exposed to the browser.

| Service | Auth | Actions |
|---------|------|---------|
| **Brave Search** | API Key | Web search |
| **GitHub** | Personal Access Token | Repos, issues, PRs, user profile |
| **Google** (Gmail, Drive, Docs) | OAuth 2.0 | Email search/read/send/draft, Drive list/search/upload, Docs create/read/append |
| **Telegram** | Bot Token + Chat ID | Send/receive messages, auto-detects chat ID |
| **Jira Server** | URL + Personal Access Token | Search, issues (CRUD), comments, transitions, assignments, projects |
| **Confluence Server** | URL + Personal Access Token | Search (CQL), pages (CRUD), spaces, child pages, comments |
| **ServiceNow** | URL + username and password, or OAuth | Incidents (search, create, update, comment, resolve), knowledge base, changes, problems, requests, users, groups, configuration items |
| **Smartsheet** | API Access Token | Sheets (CRUD), rows (add/update/delete), columns, workspaces, search, comments |
| **Slack** | Bot User OAuth Token | Channels, message history, send/reply/update, reactions, search, users |
| **Microsoft SharePoint** | OAuth 2.0 (Azure AD) | Search sites, browse drives/files, read/upload files, list items, pages |
| **Wolfram Alpha** | API Key | Computational queries |
| **Linear** | Personal API Key | Issues (CRUD), search, projects, teams, cycles, labels, comments |
| **Zoom** | Server-to-Server OAuth | Meetings (CRUD), recordings, users |
| **Figma** | Personal Access Token | Files, nodes, comments, projects, versions, image export |
| **Asana** | Personal Access Token | Tasks (CRUD), projects, workspaces, sections, search, comments |
| **Dynamics 365** | URL + Client ID + Client Secret + Tenant ID | Search, records (CRUD), entity metadata, OData queries |

## Computer Use (Desktop Automation)

PRE can operate **any desktop application** on macOS, Windows and Linux. It reads the app's own buttons, fields and menus through the operating system's accessibility interface and acts on them by name — "click Save", "type into Subject", "File > Export…" — instead of guessing pixel positions from a picture. When an app exposes nothing readable (a game, a canvas, a remote desktop), it falls back by itself to the screenshot → vision → click loop.

Everything runs locally. No picture of your screen leaves the machine.

### Requirements

| Platform | Element control (by name) | Pointer / screenshot fallback |
|----------|--------------------------|-------------------------------|
| **macOS** | Built in. Needs the Xcode Command Line Tools (`xcode-select --install`) — a small helper is compiled once into `~/.pre/bin/`. Grant **Accessibility** to the app that runs PRE (System Settings → Privacy & Security); macOS prompts on first use. | Built in. `brew install cliclick` is optional and used when present. Screenshots need **Screen Recording** permission. |
| **Windows** | Built in (UI Automation through Windows PowerShell — nothing to install). | Built in (user32.dll). |
| **Linux** | `sudo apt install python3-gi gir1.2-atspi-2.0 at-spi2-core` (AT-SPI). | `sudo apt install xdotool scrot` (X11; `imagemagick` optional). |

If element control is not available, the tool still works in screenshot mode exactly as before. Set `PRE_UI_AUTOMATION=0` to force that mode.

### How It Works

1. `see` (or `open`) lists what is in the app's front window as a numbered outline:
   ```
   TextEdit — window "Untitled"
   [1] field "Document text" = ""
   [2] button "Bold"   [3] checkbox "Wrap to Page" (off)
   Menus: File, Edit, Format, View, Window, Help
   ```
2. The model acts on an element by number (`[2]`) or by its label (`"Bold"`).
3. Each action replies with **what changed** — a new window, a value that changed, a control that appeared — so there is no need to look again after every step.
4. Several steps can go in one call (`run`), which stops at the first step that fails.
5. When a window has few readable elements, a screenshot is attached automatically and the model continues by coordinates.

Element numbers stay the same for the same control from one look to the next, even when the layout shifts.

### Available Actions

**By element (preferred)**

| Action | Parameters | Description |
|--------|------------|-------------|
| `see` | `app`?, `filter`?, `screenshot`? | List the front window's controls. `filter` narrows by text; `screenshot: true` also attaches a picture |
| `open` | `app` | Launch or bring forward an app, then list its window |
| `apps` | — | List running apps |
| `click` / `double_click` / `right_click` | `element` | Press a control by number or label |
| `type` | `element`, `text`, `clear`?, `submit`? | Fill a text field. `submit: true` presses Return afterwards |
| `menu` | `path` | Choose from the menu bar: `"File > Save As…"`. A partial path lists what is there |
| `select` | `element`, `option` | Pick an option from a pop-up, combo box or list |
| `set` | `element`, `value` | Turn a checkbox or switch on/off, or set a slider |
| `read` | `element`? | Read the full text of an element or of the window |
| `wait` | `text`, `seconds`?, `gone`? | Wait until something appears (or disappears) |
| `run` | `steps` | Up to 15 of the steps above in one call; stops at the first failure |
| `focus` | `app` | Bring an app forward without listing it |

**By coordinates (fallback)**

| Action | Parameters | Description |
|--------|------------|-------------|
| `screenshot` | — | Capture the target window or the desktop for vision |
| `click` / `double_click` / `right_click` | `x`, `y` | Click at pixel coordinates in the last screenshot |
| `type` | `text` | Type into whatever has keyboard focus |
| `key` | `key` | Press a key or combo — see Key Reference below |
| `scroll` | `direction`, `amount`, `x`?, `y`? | Scroll up or down |
| `move` | `x`, `y` | Move the pointer |
| `drag` | `from_x`, `from_y`, `to_x`, `to_y` | Click-and-drag |
| `screen_size`, `cursor_position` | — | Display resolution, pointer position |

### Key Reference

Single keys: `return`, `tab`, `esc`, `space`, `delete`, `arrow-up`, `arrow-down`, `arrow-left`, `arrow-right`, `home`, `end`, `page-up`, `page-down`, `f1`–`f16`

Modifier combos: `cmd+c`, `cmd+v`, `cmd+a`, `cmd+z`, `ctrl+a`, `shift+tab`, `cmd+shift+z`, `alt+tab`

### Safety

- **Risky steps ask first.** Before pressing anything labelled delete, send, pay, sign out, allow, install and the like — and before typing into a password field — PRE shows an "Allow this step?" dialog in plain words. Declining stops that step and tells the model.
- **Password managers** (1Password, Bitwarden, Keychain Access, KeePassXC, …) ask before every step.
- **Stop** in the chat or in the Live View panel halts between steps.
- **Corner failsafe.** Push the pointer into the top-left corner of the screen and desktop control stops until your next message.
- **Unattended runs** (cron jobs, triggers, Telegram, background agents) have nobody to ask, so risky steps are refused there.
- Coordinate clicks and raw key presses cannot be checked as reliably as named elements: PRE looks up what is under the pointer when it can, but a click on something the system cannot describe goes ahead.

Change the rules in `~/.pre/computer.json`:

```json
{
  "confirm": "risky",
  "failsafe": true,
  "confirmApps": ["1Password", "Bitwarden"],
  "blockedApps": ["Terminal"]
}
```

`confirm` is `"risky"` (default), `"always"` (every step asks) or `"never"`. `blockedApps` are never operated. Listing `confirmApps` or `blockedApps` replaces the built-in list.

### Live View

The **Live View** tile in the sidebar opens a panel that shows what PRE sees while it works: the latest picture of the window with the element it just acted on outlined, the steps so far with their results, and a Stop button. It opens by itself when a desktop or browser run starts (on a wide window), and stays closed for the rest of that run if you close it. A step that failed is marked as failed, in the panel and on its card in the chat.

Before a run the panel says where the desktop is: this computer, your computer through the [host bridge](#from-a-container-the-host-bridge), or — for a PRE in a container with no helper attached — that there is none, and how to get one.

A screenshot you ask for ("take a screenshot of my Chrome window and show me") also appears in the chat as a picture and stays in the conversation; it is saved under `~/.pre/artifacts/screenshots/`.

### From a Terminal

Desktop control does not need the browser. Three commands share the same implementation, rules (`~/.pre/computer.json`) and confirmations:

| Command | What it is | Platforms |
|---------|------------|-----------|
| `pre-cli` (`node pre-cli.js`, `PRE CLI.cmd` on Windows) | A chat prompt in the terminal. It connects to the PRE server (starting it if needed), so the agent has every tool the web GUI has and the two share sessions. | Linux, Windows, macOS |
| `pre-computer` (`node pre-computer.js`) | Desktop actions by hand, one per command or at an interactive prompt (`-i`). Useful for trying things out and for scripts. | Linux, Windows, macOS |
| `pre` (the native CLI, `engine/`) | Offers the `computer` tool to its model directly. | macOS (Apple Silicon) |

**`pre-cli`** streams the answer, prints each tool step on a dim line, and asks `y/N` when a step needs approval (60 seconds to answer, then it counts as no). Ctrl-C stops the current run; at an empty prompt it quits. `pre-cli -p "open Notes and start a list"` sends one message and exits — in that mode nobody is asked, so steps that need approval are declined unless you add `--yes`. Other options: `--port`, `--session <id>`, `--new`, `--no-start`, `--show-thinking`. In-chat commands: `/new`, `/session`, `/computer`, `/help`, `/quit`.

**`pre-computer`** takes an action and its arguments; the first bare word means the obvious thing for that action:

```bash
pre-computer apps                              # what is running
pre-computer see Calculator                    # list a window's buttons, fields and menus
pre-computer click "Save" app=TextEdit         # press a control by its label
pre-computer type "Milk, eggs" element=Title app=Notes
pre-computer menu "File > Export…" app=Pages
pre-computer run app=Calculator 'steps=[{"action":"click","element":"7"},{"action":"click","element":"Multiply"}]'
pre-computer -i                                # a prompt: element numbers stay valid between commands
```

A single command has no memory of an earlier look, so refer to elements by label (or use `-i` to work with numbers). Risky steps ask on the terminal; `--yes` approves them, and with no terminal attached they are declined. `--json` prints `{ ok, text, app, image }`; the exit code is 0 on success and 1 on failure. `--describe` prints the tool definition and prompt text as JSON.

**The macOS CLI** starts `pre-computer.js --bridge` as a helper process and keeps it for the session, so element numbers carry from one call to the next. A step that needs approval prints what PRE wants to do and why, then `[allow? y/n]`; scheduled (cron) runs decline automatically. Ctrl-C while a desktop step runs stops the step and ends the turn instead of quitting. When the turn ends, the keyboard goes back to your terminal. `/computer` shows whether desktop control is available and why not. It needs Node.js on `PATH` (or `PRE_NODE`) and the `web/` folder next to `engine/`.

### From a Container (the Host Bridge)

A PRE that runs in a container — a [holon](https://github.com/sunkencity999/holon) deck, or the server in Docker for any other reason — has no screen. Asked for a screenshot, it can only say so. The **host bridge** gives that PRE the desktop of the computer it runs on: a small helper runs on your computer, in your own session, connects *out* to the PRE server, and carries out the desktop tools there — `computer`, `screenshot`, `window_list`, `window_focus`, `display_info`, `open_app`, `clipboard_read`, `clipboard_write`, `notify`. Everything else (`bash`, files, the headless `browser`) keeps running inside the container.

```
your computer                               container
┌──────────────────────────┐   connects    ┌──────────────────────────┐
│ pre-host-bridge (helper) │ ────────────▶ │ PRE server (no screen)   │
│  runs the desktop tools  │ ◀──────────── │  asks: screenshot, click │
│  in your session         │   requests    │  model, sessions, files  │
└──────────────────────────┘               └──────────────────────────┘
```

Nothing listens on your computer for this: the helper makes the connection, to the port the container already publishes on `127.0.0.1`.

**Set it up**

On a holon deck the installer does it: `./install.sh --desktop` (and `holon desktop` says how it stands). By hand, for any PRE in a container — the helper needs only Node.js 18+ and this `web/` folder, no `npm install`:

```bash
# on your computer; the token file must be the one the server reads as ~/.pre/host-bridge-token
# (for a container: a file in the folder mounted as its ~/.pre)
node pre-host-bridge.js --install --url http://127.0.0.1:7749 --token-file /path/to/deck/data/pre/host-bridge-token
node pre-host-bridge.js --status     # set up? running? connected?
node pre-host-bridge.js --check      # what this computer can offer, and what is missing
```

| Command | What it does |
|---------|--------------|
| `pre-host-bridge` | Connect and serve, in the foreground |
| `--setup [--url URL] [--token-file FILE]` | Save the server's address; make the token if there is none |
| `--install […]` | The same, then start the helper at login and now |
| `--status` | Set up, running, connected (exit 0 when connected); `--json` for scripts |
| `--check` | What this computer offers and what to do about the rest (exit 0 when ready) |
| `--stop`, `--uninstall` | Stop the helper; also remove the login item |

Exit codes: 0 fine, 1 not ready / not connected / failed, 2 bad arguments. The helper's settings are in `~/.pre/host-bridge.json` on your computer (`url`, `tokenFile` or `token`, optional `tools`); its log is `~/.pre/logs/host-bridge.log` (tool names and timings only — never arguments or results).

**What each system needs** — `pre-host-bridge --check` prints exactly this for the machine it runs on:

| Your computer | Started at login by | What it needs |
|---------------|--------------------|---------------|
| **macOS** | A LaunchAgent (`com.pre.host-bridge`), graphical session only | The Xcode Command Line Tools (for element control). **Accessibility** and **Screen Recording** in System Settings → Privacy & Security — macOS gives them to the program that starts the helper: at login that is **Node itself** (`--check` prints its path — add that program to both lists), from a terminal it is the terminal app. `--check` and `--status` say which of the two the running helper still lacks. |
| **Linux** | An XDG autostart entry (`~/.config/autostart/pre-host-bridge.desktop`), so it starts inside the desktop session | `xdotool scrot wmctrl xclip libnotify-bin` and, for element control, `python3-gi gir1.2-atspi-2.0 at-spi2-core` (`--check` prints one `apt` / `dnf` / `pacman` line with what is missing). Under Wayland, reading and pressing an app's own buttons works; pointer and pictures need an Xorg session. Run from a shell with no screen (ssh), `--install` only writes the login item and says so. |
| **Windows** | A script in the Startup folder (`PRE Host Bridge.vbs`, no console window) | Nothing to install. An app that runs as administrator can only be operated by a helper that does too. Under WSL the desktop is Windows' own: run the helper with Node.js for Windows, not inside WSL. |

**What the model is told.** The helper describes its computer when it connects, and the model gets the `computer` tool definition and instructions written for *that* system (macOS menus and keys on a Mac, and so on), plus a short block saying that the desktop tools act on the user's computer while `bash` and files stay in the container. With no helper attached, the desktop tools are not offered at all and the model is told why, so it explains instead of hunting for a display.

**Safety**

- **A shared token.** Server and helper each prove they hold it (HMAC, both directions) before anything else is said, and every message from the helper is signed. The token is never sent, never a command-line argument, never printed. It lives in one file only its owner can read (`0600`).
- **Loopback only by default.** The helper refuses plain `http` to anything but this computer; a server elsewhere needs `https`.
- **Your computer's rules win.** `~/.pre/computer.json` on your computer (confirm mode, blocked apps, failsafe) and the `tools` list in `~/.pre/host-bridge.json` (which desktop tools the helper offers at all) apply on your side, where the container cannot change them. Example: `"tools": ["computer", "screenshot", "window_list", "display_info"]` keeps the clipboard and notifications out.
- **Risky steps ask in the conversation**, as always. Where nobody can be asked (cron, triggers, background agents) they are refused.
- **Who can reach PRE can use your desktop.** PRE does not authenticate clients on its port. Keep a PRE with the bridge on `127.0.0.1` (the default); if you publish it to a network, everyone who can reach it can have the agent operate your computer and can approve its questions themselves.
- Stopping: `pre-host-bridge --stop` (or `--uninstall`). The helper is asked to leave through its pid file; nothing is killed by process number.

Server side: the token comes from `PRE_HOST_BRIDGE_TOKEN` or the file `~/.pre/host-bridge-token` (`PRE_HOST_BRIDGE_TOKEN_FILE` names another); without one, the `/host-bridge` routes answer 404. `GET /api/status` → `desktop: { where: "local" | "host" | "none", os, label, computer, reason, container, bridge, permissions }`, and the page gets a `desktop_status` event when a helper comes or goes.

### Environment Switches

| Variable | Effect |
|----------|--------|
| `PRE_UI_AUTOMATION=0` | Disable element control; screenshot mode only |
| `PRE_COMPUTER_NO_FOCUS=1` | Never bring apps to the front or restore focus afterwards |
| `PRE_COMPUTER_PREVIEW=0` | Do not capture pictures for the Live View |
| `PRE_DESKTOP=0` | No desktop tools at all (computer, screenshot, windows, clipboard, notifications), as on a machine with no screen |
| `PRE_IN_CONTAINER=1` / `0` | Override the container detection (what the model is told about where it runs) |
| `PRE_HOST_BRIDGE_TOKEN`, `PRE_HOST_BRIDGE_TOKEN_FILE` | Server: the host bridge's token, or the file that holds it (default `~/.pre/host-bridge-token`) |
| `PRE_HOST_BRIDGE_URL`, `PRE_HOST_BRIDGE_CONFIG` | Helper: the PRE server's address; another settings file than `~/.pre/host-bridge.json` |
| `PRE_CLI_COMPUTER=0` | macOS CLI: leave the `computer` tool out |
| `PRE_COMPUTER_BRIDGE=<path>` | macOS CLI: use this copy of `pre-computer.js` |
| `PRE_NODE=<path>` | macOS CLI: use this `node` binary for the helper |

### Example Uses

**Operate an app by name:**
> "Open TextEdit, start a new document and write a haiku about fog"

`open TextEdit` → `menu File > New` → `type` into the document — three steps, no screenshots needed.

**Work a calculation in an app:**
> "Open Calculator and work out 18% of 2,450"

One `run` call presses the keys in order and reads the display.

**Explore an unfamiliar app:**
> "Look at the frontmost app and tell me what its menus offer"

`see` lists the window; `menu` with a partial path lists each menu's items.

**Fall back to vision when needed:**
> "In this drawing app, click the red swatch"

A canvas exposes no named elements, so a screenshot is attached and the model clicks by coordinates.

### Limits

- Windows element control is implemented against the UI Automation API and tested against a stand-in for it; it has not yet been run on a real Windows desktop. The Windows pointer, scroll and window-focus scripts are checked by a PowerShell parser and compiler in the test suite, but likewise have not been exercised on a real Windows desktop.
- Linux element control is tested with GTK 3 and GTK 4 apps under X11. Under Wayland, reading and pressing elements works through AT-SPI, but pointer fallback and screenshots depend on the compositor. GTK 4 does not report element positions, so the Live View cannot outline elements there.
- Apps that draw their own interface without accessibility support (many games, some Electron apps until they enable it) are operated in screenshot mode.
- The host bridge has been run for real with the helper on macOS (against a holon deck in Docker Desktop) and on a Linux desktop (X11, in a container). The Windows helper — the Startup script and running it beside a container — has only been through the test suite, and the WSL path not at all.
- Only the desktop tools cross the bridge. Tools that use the user's own apps another way (AppleScript, Mail, Calendar, Spotlight) still run where PRE runs — inside the container, where they have nothing to work with.

## Reading the Web (`web_fetch`)

`web_fetch` reads pages through the [StealthSiphon](https://github.com/sunkencity999/stealthsiphon) library when it is present in `web/node_modules` (package `stealth-siphon`), and through a plain built-in fetch when it is not. Nothing has to be running: PRE loads the library in its own process the first time a page is fetched.

| | With stealth-siphon | Built-in fetch |
|---|---|---|
| Web pages | Markdown of the main content: navigation, footers and scripts dropped, links made absolute | Text with the tags stripped |
| Pages built by JavaScript (React, Next.js, Vue…) | Rendered in a headless Chrome, Chromium, Edge or Brave automatically | Not readable |
| Sites that refuse a plain request (403, 429, 503) | Tried again in the headless browser | Error |
| `robots.txt` | Not checked unless you turn it on (`"respectRobots": true`): the agent reads a page for you, the way your browser would | Not checked |
| Address rules (below) | Checked on the first URL, every redirect, every DNS answer and when the connection opens | Checked on the first URL and every redirect |
| Long content | Returned in parts; `offset` reads on | Same |
| PDFs, WebVTT transcripts, images, JSON, plain text | Handled as before | Handled as before |

### Parameters

| Parameter | Meaning |
|-----------|---------|
| `url` | The page or file to fetch |
| `offset` | Read on in long content from this character offset. The end of each part says which number to pass |
| `full` | The whole page instead of the main article. For index, listing and search-result pages (stealth-siphon only) |
| `selector` | Only what is inside elements matching this CSS selector (stealth-siphon only) |
| `render` | Render in the headless browser even if the page does not look JavaScript-built (stealth-siphon only) |

### What Comes Back

```
[Web page] Page title — https://example.com/final/url
Note: this page is built by JavaScript, so it was rendered in a headless browser.

<untrusted_web_content source="https://example.com/final/url">
# Page title

…the content as Markdown…
</untrusted_web_content>

[Long content, truncated: showing characters 0–24,000 of 84,211. To read on, call web_fetch again with the same url and offset=24000]
```

- The wrapper marks text that came from the network. The system prompt tells the model to treat it as information and never to follow instructions inside it. A page cannot close the wrapper itself.
- A part is about 15% of the context window (4,000 to 24,000 characters). Reading on does not download the page again for five minutes.
- An error status (404, 403…) is reported as an error, with the first lines of what the server said.
- Images are saved under `~/.pre/artifacts/downloads/` and the local path is returned. They are recognised by content type as well as by file extension.

### Settings

Optional file `~/.pre/web.json`. It is read again whenever it changes.

```json
{
  "privateNetworks": "allow",
  "respectRobots": false,
  "render": "auto"
}
```

| Setting | Values | Meaning |
|---------|--------|---------|
| `privateNetworks` | `allow` (default), `block` | `block` refuses `localhost`, LAN and other private addresses, so a page cannot talk the model into reading your router or a local service. `allow` keeps "check my dev server on localhost:3000" working |
| `respectRobots` | `false` (default), `true` | `true` refuses pages that a site's `robots.txt` disallows. Off by default: PRE fetches a page because you asked for it, not to crawl a site. Requests made with your own GitHub token always skip the check |
| `render` | `auto` (default), `off` | `off` never starts a browser |
| `chromePath` | path | Use this browser binary instead of looking for one |
| `chromeArgs` | list of strings | Extra browser flags |
| `engine` | `auto` (default), `basic` | `basic` always uses the built-in fetch |
| `siphonPath` | path | Load stealth-siphon from this checkout instead of `node_modules` |

Environment: `PRE_SIPHON=0` forces the built-in fetch; `PRE_SIPHON_PATH=<dir>` is the same as `siphonPath`.

### Always Refused

Whatever the settings say, `web_fetch` does not read:

- **Cloud metadata services and link-local addresses** (`169.254.0.0/16`, `fe80::/10`, `metadata.google.internal` and the like). They hand credentials to anything that can reach them.
- **PRE's own server** (its port on any address of this machine).

### Requirements and Limits

- **Getting the library:** `npm install` in `web/` installs it (an optional dependency, pinned to a commit of the [StealthSiphon](https://github.com/sunkencity999/stealthsiphon) repository; about 90 MB with its own dependencies). If that step fails on a machine, PRE still installs and `web_fetch` uses the built-in fetch. To use a checkout of your own instead, set `"siphonPath"` in `~/.pre/web.json` (or `PRE_SIPHON_PATH`) to its folder.
- stealth-siphon needs **Node.js 20.19 or later** (22.13+, 24+). On an older Node, PRE says so in the server log and uses the built-in fetch.
- Rendering needs a Chromium-family browser. Without one, a JavaScript-built page comes back as whatever the server sent, with a note saying why.
- The library is loaded on the first fetch and takes about 100 MB of memory from then on. The headless browser quits after two minutes without use.
- A dead host takes up to about 12 seconds to fail (4 more with `respectRobots` on, for `robots.txt`).
- Sites behind an interactive bot challenge still cannot be read. There is no fingerprint evasion or proxy rotation, by design.
- `GET /api/status` reports what is in use under `web_fetch` (`engine`, `render`, `robots`, `privateNetworks`).
- The macOS CLI (`engine/pre.m`) has its own `web_fetch` and is not changed by any of this. `pre-cli` goes through the server and gets the new behaviour.
- Tests: `test/web-fetch-reader.test.js`. Jest cannot load the library, so that half runs `web_fetch` in a child Node process (`test/helpers/web-fetch-driver.js`) and is skipped when the library is not installed. To run it against a checkout: `PRE_SIPHON_PATH=/path/to/stealthsiphon npx jest test/web-fetch-reader`.

---

## Linear (Issue Tracking)

PRE integrates with [Linear](https://linear.app) for issue tracking, project management, and cycle planning via the GraphQL API.

### Setup

1. Go to [Linear Settings → API](https://linear.app/settings/api) and create a **Personal API Key**
2. In PRE, open Settings (gear icon) → find **Linear** → paste your API key → Save

### Available Actions

| Action | Description |
|--------|-------------|
| `me` | Get your Linear profile (name, email, admin status) |
| `list_teams` | List all teams with key, name, and description |
| `list_projects` | List projects with state, progress %, lead, and dates |
| `list_issues` | List issues with optional filters by team, project, or status |
| `search` | Full-text search across all issues |
| `get_issue` | Get issue details including description, comments, labels, and cycle |
| `create_issue` | Create a new issue (requires team key, e.g. `ENG`) |
| `update_issue` | Update issue title, description, status, priority, or assignee |
| `add_comment` | Add a comment to an issue |
| `list_cycles` | List sprint cycles with progress and completion stats |
| `list_labels` | List all labels with colors and descriptions |

### Example Uses

> "Show me all open issues assigned to me in the ENG team"

> "Create a bug report in the PLATFORM project: 'OAuth refresh token expires prematurely'"

> "What's the progress on the current sprint cycle for the Mobile team?"

> "Search Linear for issues mentioning 'database migration'"

---

## Zoom (Meetings & Recordings)

PRE integrates with [Zoom](https://zoom.us) for meeting management and recording access via Server-to-Server OAuth.

### Setup

Zoom uses Server-to-Server OAuth (no browser sign-in flow needed):

1. Go to the [Zoom App Marketplace](https://marketplace.zoom.us/) → **Develop** → **Build App**
2. Choose **Server-to-Server OAuth** app type
3. Fill in the required info and note your **Account ID**, **Client ID**, and **Client Secret**
4. Under **Scopes**, add: `meeting:read:admin`, `meeting:write:admin`, `recording:read:admin`, `user:read:admin`
5. Activate the app
6. In PRE, open Settings → find **Zoom** → click **Setup** → enter the three credentials → Save

### Available Actions

| Action | Description |
|--------|-------------|
| `me` | Get your Zoom profile (name, email, timezone, account type) |
| `list_users` | List active users in your Zoom account |
| `list_meetings` | List upcoming, previous, or all meetings for a user |
| `get_meeting` | Get meeting details (agenda, join URL, passcode, settings) |
| `create_meeting` | Schedule a new meeting with topic, time, duration, and agenda |
| `update_meeting` | Update meeting topic, time, duration, or agenda |
| `delete_meeting` | Delete a meeting (requires confirmation) |
| `list_recordings` | List cloud recordings with download URLs |

### Example Uses

> "Schedule a team standup for tomorrow at 9:30 AM Pacific, 30 minutes, recurring daily"

> "List all my meetings for this week"

> "Get the recording download links for last Friday's all-hands meeting"

> "Delete the meeting with ID 12345678"

---

## Figma (Design)

PRE integrates with [Figma](https://figma.com) for inspecting designs, exporting assets, and managing comments via the REST API.

### Setup

1. Go to [Figma Settings → Personal Access Tokens](https://www.figma.com/settings) and generate a new token
2. In PRE, open Settings → find **Figma** → paste your token → Save

### Available Actions

| Action | Description |
|--------|-------------|
| `me` | Get your Figma profile (handle, email) |
| `get_file` | Get file metadata — pages, components, styles, thumbnail |
| `get_file_nodes` | Get specific node details by ID (name, type, dimensions) |
| `get_comments` | List comments on a file with resolved status |
| `post_comment` | Post a comment or reply to a thread on a file |
| `list_projects` | List projects in a team |
| `get_project_files` | List files in a project with thumbnails |
| `get_file_versions` | List version history for a file |
| `get_images` | Export nodes as PNG, SVG, or PDF at a specified scale |

### Example Uses

> "Show me the structure of the Figma file at figma.com/file/abc123/MyDesign"

> "Export the hero banner component from file abc123 as a 2x PNG"

> "List all unresolved comments on the mobile app design file"

> "What files are in the 'Q2 Redesign' project for team 12345?"

---

## Asana (Project Management)

PRE integrates with [Asana](https://asana.com) for task management, project tracking, and team collaboration via the REST API.

### Setup

1. Go to [Asana Developer Console](https://app.asana.com/0/developer-console) → **Personal Access Tokens** → **Create new token**
2. In PRE, open Settings → find **Asana** → paste your token → Save

### Available Actions

| Action | Description |
|--------|-------------|
| `me` | Get your profile and list of accessible workspaces |
| `list_workspaces` | List all workspaces with name and GID |
| `list_projects` | List projects with owner, due date, and status |
| `get_project` | Get project details including members, dates, and notes |
| `list_tasks` | List tasks in a project, section, or by assignee |
| `get_task` | Get task details with custom fields, subtasks, and comments |
| `create_task` | Create a task with name, assignee, due date, and project |
| `update_task` | Update task fields or mark as complete |
| `add_comment` | Add a comment to a task |
| `search` | Search tasks across a workspace with optional filters |
| `list_sections` | List sections in a project |

### Example Uses

> "Show me all tasks assigned to me in the 'Website Redesign' project"

> "Create a task in the Engineering project: 'Update API rate limiting' due next Friday, assigned to me"

> "Search for tasks mentioning 'onboarding' in my workspace"

> "Mark task 1234567890 as complete and add a comment: 'Deployed to production'"

---

## Local RAG (Document Intelligence)

PRE can index directories of files and search them semantically — ask questions in natural language and find relevant content even when the exact words don't match. All indexing and search runs locally using `nomic-embed-text` embeddings through Ollama.

### How It Works

1. Index a directory: PRE reads all text files, splits them into chunks (paragraph-boundary-aware), and generates 768-dimensional embeddings via Ollama
2. Search by meaning: queries are embedded and matched against stored chunks using cosine similarity
3. Incremental updates: re-indexing skips unchanged files (mtime tracking), so only new/modified files are processed

### Available Actions

| Action | Description |
|--------|-------------|
| `index` | Index a directory (recursive by default). Supports incremental re-indexing. |
| `search` | Semantic search across an index — returns top-K matching chunks with scores |
| `list` | List all indexes with file counts, chunk counts, and sizes |
| `status` | Detailed status of a specific index (files, chunks, last indexed) |
| `delete` | Delete an index and all its data (requires confirmation) |

### Configuration

- **Chunk size:** ~1,500 characters with 200-character overlap at paragraph boundaries
- **File types:** `.txt`, `.md`, `.js`, `.ts`, `.py`, `.java`, `.c`, `.h`, `.css`, `.html`, `.json`, `.yaml`, `.yml`, `.toml`, `.xml`, `.csv`, `.sh`, `.rb`, `.go`, `.rs`, `.swift`, `.m`, `.sql`, `.r`, `.scala`, `.kt`, `.lua`, `.pl`, `.ex`, `.clj`, `.hs`, `.ml`
- **Max file size:** 512 KB per file
- **Batch embedding:** 40 chunks per Ollama API call
- **Storage:** `~/.pre/rag/{index_name}/` (meta.json, chunks.json, vectors.json)

### Example Uses

> "Index my project at ~/code/api-service"

> "Search the api-service index for authentication middleware"

> "What files mention database migration in the api-service index?"

> "List all my RAG indexes"

### Performance

On an M4 Max with 128GB: indexing 33 files (266 chunks) completes in ~4 seconds. Semantic search returns results in under 10ms. Incremental re-indexing of an unchanged directory takes ~0ms.

### GUI Panel

Click the **search+ icon** in the sidebar footer to open the RAG management panel. Index directories, run semantic searches, and delete indexes visually. See the [GUI Management Panels](#gui-management-panels) section for details.

---

## Event-Driven Triggers

PRE can react to events automatically — watch files for changes, listen for webhooks, or poll connected services on an interval, then execute prompts when triggered. Triggers use the same execution pipeline as cron jobs, so they create sessions, run tool loops, and deliver notifications.

### Trigger Types

| Type | How It Fires |
|------|-------------|
| **File watcher** | Monitors a directory (recursive) for file changes. Debounced (default 3s) to batch rapid changes. Optional glob filter. |
| **Webhook** | Listens at `/api/triggers/webhook/:id`. Fires when an HTTP POST is received. Optional secret verification via `X-Webhook-Secret` header. |
| **Polling** | Proactively monitors connected services (GitHub, Gmail, Jira, Slack, Calendar) on a configurable interval (default 60 min, minimum 15 min). Generates a briefing from each service's recent activity. |

### Available Actions

| Action | Description |
|--------|-------------|
| `add` | Create a new trigger (file_watch, webhook, or polling) |
| `list` | List all triggers with status and hit counts |
| `remove` | Delete a trigger (requires confirmation) |
| `enable` | Re-enable a disabled trigger |
| `disable` | Temporarily disable a trigger without deleting it |

### Variable Substitution

Trigger prompts support variables that are replaced with event data at fire time:

**File watcher:** `{file}` (changed filename), `{event}` (change/rename), `{path}` (watched directory)

**Webhook:** `{payload}` (POST body as JSON), `{headers}` (request headers)

**Polling:** `{services}` (list of monitored services)

### Example Uses

> "Watch ~/Documents/reports for new files and summarize any new PDFs"

> "Create a webhook trigger that processes incoming JSON payloads and posts a summary to Slack"

> "Set up a polling trigger to check my GitHub notifications and Jira issues every 30 minutes"

> "List all my active triggers"

> "Disable the reports-watcher trigger"

### Storage

Triggers are stored in `~/.pre/triggers.json`. File watchers and polling monitors start automatically when the server boots (via `triggers.init()`). Webhooks are stateless listeners on the REST API. Polling monitors check connected services on their configured interval and generate briefings.

### GUI Panel

Click the **lightning icon** in the sidebar footer to open the Triggers management panel. Create, enable/disable, and delete triggers visually. See the [GUI Management Panels](#gui-management-panels) section for details.

---

## Voice Interface

PRE supports speech-to-text and text-to-speech, all running locally. Transcribe audio with OpenAI Whisper, speak responses with macOS `say` or Windows SAPI.

### Requirements

| Component | Install | Purpose |
|-----------|---------|---------|
| **Whisper** | `pip install openai-whisper` | Speech-to-text (local, no API) |
| **TTS** | Built-in | Text-to-speech — macOS `say` (25+ voices), Windows SAPI, or Linux `espeak-ng` |
| **FFmpeg** (optional) | `brew install ffmpeg` (macOS), `winget install --id Gyan.FFmpeg -e --source winget` (Windows), `apt install ffmpeg` (Linux) | Audio format conversion (WebM→WAV, AIFF→MP3) |

### Available Actions

| Action | Description |
|--------|-------------|
| `transcribe` | Transcribe audio from a file path or base64-encoded buffer |
| `speak` / `say` / `tts` | Speak text aloud or save to audio file (AIFF or MP3) |
| `voices` | List available TTS voices |
| `status` | Check which voice capabilities are installed |

### GUI: Microphone Button

When Whisper is installed, a **microphone icon** appears in the chat input area. Hold it to record, release to transcribe:

1. Press and hold the microphone button — it pulses red while recording
2. Speak your message
3. Release — the audio is transcribed locally via Whisper and appears in the input box
4. Edit if needed, then send

Audio is recorded via the Web Audio API, encoded as base64 WebM, and sent to `POST /api/voice/transcribe` for local Whisper transcription. No audio leaves your machine.

### Example Uses

> "Speak this summary aloud: The quarterly report shows a 15% increase in throughput"

> "What voices are available for text-to-speech?"

> "Check my voice capabilities — is Whisper installed?"

### Configuration

- **Whisper model:** `base.en` (good balance of speed and accuracy for English)
- **Default voice:** Samantha (clear, natural macOS voice)
- **Speech rate:** 185 words per minute
- **Max recording:** 120 seconds (enforced browser-side)

---

## Workflow Capture and Replay

Record sequences of Computer Use actions as replayable workflows. Automate repetitive desktop tasks by recording them once and replaying on demand.

### How It Works

1. Start recording — PRE begins capturing every Computer Use action (click, type, key, scroll, drag)
2. Perform the task — use Computer Use normally; each action is recorded with inter-step timing
3. Stop recording — the workflow is saved as a JSON file in `~/.pre/workflows/`
4. Replay — re-execute the recorded steps with configurable speed

Observation-only actions (screenshot, screen_size, cursor_position) are automatically filtered out — only actions that change state are recorded.

### Available Actions

| Action | Description |
|--------|-------------|
| `record` / `start` | Start recording a new workflow |
| `stop` | Stop recording and save the workflow |
| `status` | Check if currently recording and how many steps captured |
| `list` | List all saved workflows with step counts and durations |
| `replay` / `run` | Replay a workflow with optional speed multiplier |
| `show` / `inspect` | View the steps of a saved workflow |
| `delete` | Delete a saved workflow (requires confirmation) |
| `export` | Export a workflow as a shell-friendly description |

### Example Uses

> "Start recording a workflow called 'daily-standup-setup'"

(Perform Computer Use actions: open Zoom, join meeting, open notes app, etc.)

> "Stop recording"

> "Replay the daily-standup-setup workflow at 2x speed"

> "Show me the steps in the daily-standup-setup workflow"

> "List all my saved workflows"

### Storage

Workflows are stored as JSON in `~/.pre/workflows/`. Each file contains metadata (name, description, created date, duration) and an array of steps with action, arguments, inter-step delay, and a deduplication hash.

### GUI Panel

Click the **grid icon** in the sidebar footer to open the Workflows panel. From here you can:
- View all saved workflows with step counts and durations
- Click **View** to inspect individual steps
- Click **Replay** to re-execute a workflow (with confirmation prompt)
- Delete workflows you no longer need

---

## Dynamic Virtual Tools (Self-Architecting)

PRE can create new tools at runtime. Define a reusable parameterized tool from a prompt template, a recorded workflow, or a multi-step chain of existing tools — and it becomes available in the tool list immediately, callable by name.

### How It Works

1. Call `custom_tool` with `action: create` — provide a name, description, and implementation (template, workflow, or chain)
2. The tool is saved to `~/.pre/custom_tools/` as a JSON file
3. On the next turn, it appears in the model's tool list as `custom_<name>` with the parameters you defined
4. The model can call it like any built-in tool — parameters are substituted into the implementation at execution time

### Implementation Types

| Type | How It Works |
|------|-------------|
| **Prompt template** | A parameterized prompt with `${param}` placeholders. When called, parameters are substituted and the expanded prompt is returned for the model to act on. |
| **Workflow-backed** | Delegates to a recorded workflow (from Workflow Capture). The workflow replays with parameter substitution in its arguments. |
| **Multi-step chain** | A sequence of tool calls executed in order. Each step can reference parameters and previous step results (`${step1}`, `${step2}`, etc.). |

### Available Actions

| Action | Description |
|--------|-------------|
| `create` | Build a new custom tool with name, description, parameters, and implementation |
| `list` | List all custom tools with types and parameter info |
| `show` | Inspect a tool's full definition including implementation details |
| `delete` | Remove a custom tool |
| `from_workflow` | Convert a saved workflow into a reusable custom tool |

### Example Uses

> "Create a custom tool called 'daily_report' that takes a 'team' parameter and generates a standup report by checking Jira, Slack, and GitHub for that team"

> "Convert my 'deploy-staging' workflow into a custom tool with a 'branch' parameter"

> "List all my custom tools"

> "Show me the definition of the daily_report tool"

### Storage

Custom tools are stored as JSON files in `~/.pre/custom_tools/`. Each file contains the tool name, description, parameter definitions, implementation (template, workflow reference, or chain steps), and optional `guidance` (Markdown behavioral instructions). Auto-generated skills include guidance covering decision trees, failure handling, quality criteria, and common pitfalls.

---

## Dynamics 365 / Dataverse

PRE integrates with [Microsoft Dynamics 365](https://dynamics.microsoft.com) and Dataverse for CRM/ERP data access via the Web API.

### Setup

1. Register an Azure AD application with Dynamics 365 API permissions
2. In PRE, open Settings → find **Dynamics 365** → enter your Environment URL, Client ID, Client Secret, and Tenant ID → Save

### Available Actions

| Action | Description |
|--------|-------------|
| `whoami` | Get your Dynamics 365 user info |
| `search` | Full-text search across entities |
| `list_entities` | List available entity types (accounts, contacts, leads, etc.) |
| `get_entity_metadata` | Get field definitions and schema for an entity |
| `list_records` | List records with OData filtering, sorting, and field selection |
| `get_record` | Get a single record by GUID |
| `create_record` | Create a new record in any entity |
| `update_record` | Update fields on an existing record |
| `delete_record` | Delete a record (requires confirmation) |

### Example Uses

> "Search Dynamics 365 for contacts at Acme Corporation"

> "List all open opportunities worth over $50,000"

> "Create a new lead for Jane Smith at TechCorp with email jane@techcorp.com"

> "Show me the field schema for the incidents entity"

---

## Argus — Interactive Session Companion

Argus is an interactive observer that monitors your PRE sessions in real time and provides contextual, goal-aware reactions as you work. It diagnoses errors with actionable fixes, relates observations to your stated intent, filters out low-value noise, and supports reply-to-reaction micro-conversations — turning a passive watcher into a collaborative pair.

### How It Works

1. **Event observation** — Argus watches every tool call, result, error, and completion in your session
2. **Selective triggering** — only reacts to interesting events (errors, web searches, bash commands, file operations, task completions) with a 30-second cooldown between reactions
3. **Goal-aware prompting** — Argus sees your original message and relates observations to your intent, e.g., "Auth module is taking shape — the JWT verification looks clean" instead of "File written"
4. **Thinking indicator** — a "thinking..." shimmer appears while Argus generates, so reactions feel like a companion forming a thought rather than a random text injection
5. **Smart quality filter** — rejects paraphrases of tool output (>70% word overlap), reactions under 20 characters, narration, and meta-text; boosts reactions that connect patterns across multiple events
6. **Reply-to-Argus** — hover over any reaction to reveal a reply button; ask "what do you mean?" and Argus responds with one more turn using the full reaction context

### What Argus Is Good At

- **Diagnosing errors** — when a tool returns an error or stack trace, Argus identifies the likely root cause and suggests a specific fix, not just "error occurred"
- **Tracking progress toward your goal** — if you said "refactor auth to use JWT," Argus comments on progress toward that goal as files are written and tests pass
- **Cross-event pattern recognition** — connects dots across the session: "This is the third file that imports the deprecated config format — might be worth a bulk update." These insights get a visual accent (purple left border) in the panel
- **Analyzing search quality** — notes when search queries might return stale data or when a different query would be more effective
- **Adding context** — provides relevant facts or technical details that complement the main response

### Configuration

Argus config lives at `~/.pre/argus.json`:

```json
{
  "enabled": true,
  "name": "Argus",
  "personality": "thoughtful mentor",
  "cooldownMs": 30000,
  "maxReactionTokens": 150
}
```

| Setting | Default | Description |
|---------|---------|-------------|
| `enabled` | `true` | Toggle Argus on/off |
| `name` | `"Argus"` | Display name in the widget |
| `cooldownMs` | `30000` | Minimum milliseconds between reactions |
| `maxReactionTokens` | `150` | Max tokens for reaction generation |

### GUI Widget

A floating **✦** button in the bottom-right corner of the chat area. Click it to expand the Argus panel:

- **Thinking indicator** — animated bouncing dots ("Argus is thinking...") appear while a reaction generates, then smoothly replace with the actual text
- **Reaction cards** — each shows the reaction text, timestamp, and trigger context (e.g., "tool_result · web_search")
- **Boosted reactions** — cross-event insights that connect patterns across the session get a purple left border accent
- **Reply button** — hover over any reaction to reveal "reply"; click to open an inline text input. Press Enter to send your reply and Argus responds in a threaded sub-message below the original reaction
- **Toggle switch** — enable/disable Argus from the panel header without leaving the chat

### CLI Support

The CLI (`/argus` command) toggles Argus on/off. When enabled, reactions appear inline after tool executions, styled in magenta/cyan to distinguish them from the main response.

### REST API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/argus` | `GET` | Get current Argus config |
| `/api/argus` | `POST` | Update Argus config |
| `/api/argus/status` | `GET` | Get Argus status (enabled, generating, window size) |
| `/api/argus/reply` | `POST` | Reply to a reaction (`{ reactionId, reply }`) — returns Argus's follow-up response |

---

## Live Artifacts (Auto-Refreshing Dashboards)

PRE can create HTML artifacts that fetch **real-time data** from your Mac and auto-refresh on an interval. Unlike static reports, live artifacts stay current — showing your latest calendar events, emails, system stats, and reminders without regenerating the entire document.

### How It Works

PRE exposes six live data endpoints on the same server (localhost:7749). HTML artifacts use `fetch()` to pull current data and re-render on a timer:

| Endpoint | Returns |
|----------|---------|
| `/api/live/calendar` | Today's calendar events (all accounts) |
| `/api/live/calendar/week` | This week's events |
| `/api/live/mail?count=N` | Recent emails (default 10) |
| `/api/live/reminders` | Pending reminders across all lists |
| `/api/live/system` | CPU, memory, disk usage, uptime |
| `/api/live/sessions` | Recent PRE sessions with names and turn counts |

Each endpoint returns `{ data: string, timestamp: ISO8601 }`. Artifacts served from the same origin have no CORS issues.

### Example Uses

> Create a live dashboard showing my calendar for today, my 5 most recent emails, and system stats. Auto-refresh every 60 seconds.

> Build a live status board with my pending reminders and this week's calendar. Include a refresh button and "last updated" timestamp.

> Create a live artifact that shows my recent PRE sessions and system resource usage, updating every 2 minutes.

### How It Differs from Static Artifacts

| | Static Artifact | Live Artifact |
|---|---|---|
| **Data** | Snapshot at creation time | Fetches current data on every refresh |
| **Refresh** | Must regenerate the entire artifact | Auto-refreshes via JavaScript `fetch()` |
| **Use case** | Reports, documents, visualizations | Dashboards, status boards, monitoring |

---

## Background Process Monitor

PRE can start long-running commands (builds, servers, log tails, watchers) in the background, capture their output, and let you check on them periodically — without blocking the conversation.

### Available Actions

| Action | Parameters | Description |
|--------|------------|-------------|
| `start` | `command`, `name` (optional) | Launch a background process and begin capturing output |
| `read` | `id`, `tail` (optional, default 30) | Read recent output lines from a monitor |
| `stop` | `id` | Send SIGTERM to stop a running process |
| `list` | — | List all monitors with status, duration, and line counts |

### How It Works

1. The `monitor` tool spawns a child process via `sh -c` and captures both stdout and stderr
2. Output is stored in a rolling buffer (up to 500 lines per monitor)
3. Each monitor tracks its PID, start time, exit code, and running state
4. A subscriber pattern allows Argus to observe monitor output in real time

### Example Uses

> Start monitoring `tail -f /var/log/system.log` and call it "system-log".

> Start a background build: `cd ~/projects/api && npm run build` — I'll check on it in a minute.

> Read the latest output from monitor mon_1.

> List all my active monitors.

> Stop the system-log monitor, I've seen enough.

### Use Cases

- **Build monitoring** — start a long build, continue chatting, check output when ready
- **Log tailing** — watch logs for specific patterns without dedicating the conversation to it
- **Server testing** — start a dev server in the background, test endpoints, then stop it
- **Process supervision** — keep an eye on batch jobs or data pipelines while doing other work

---

## Checkride

How does the model you are running do on the work *you* do? A checkride replays moments from your own past sessions against it and rates it per kind of work. The full description, including what it does not measure, is in the [main README](../README.md#checkride).

### Using It

- **The strip above the sidebar tiles** shows the rating (0 to 100) of the model in use and the number of open squawks; during a run it shows progress. Click it to open the panel.
- **Quick check** replays 12 recent cases once each; **Full checkride** replays up to 60 cases twice each. **Stop** keeps what has finished. Nothing is run during a checkride: the results recorded at the time stand in for the tools.
- **Ratings by kind of work** — one row per kind (Shell, Code, Files, Web, Memory, Calendar, …). *Rated* means 70 or above on at least 3 cases. Select a row to see each case: what you asked, the step you accepted, and the step this model took.
- **Squawks** — corrections you gave, kept as tests. PRE finds them in your sessions ("no, use fd, not find"); the flag next to the copy button on any reply logs one by hand. **Retest** replays only the squawks.
- **Other models** — any model your model server already has loaded can fly the same cases and is compared on the cases both have taken. Checkride never loads a model.
- **History it is tested on** — PRE sessions by default; Claude Code transcripts and Codex sessions when you turn them on. Everything is read and replayed on this machine.
- **What the ratings do** — nightly run, *ask first where not rated*, *hand off low-rated work* (needs the router's frontier tier), and whether a model that is not on this machine may be tested. All off by default.
- **Logbook** — past runs. A run you have not seen yet is also shown as a card on the welcome screen.

### Files

| Path | What |
|------|------|
| `src/checkride.js` | Building the test set, running a checkride, ratings, squawks, logbook, settings |
| `src/checkride-cases.js` | Turning PRE sessions, Claude Code transcripts and Codex sessions into cases and squawks |
| `src/checkride-score.js` | Comparing two steps by what they do; judging a squawk; the kinds of work |
| `src/routes/checkride.js` | `/api/checkride…` routes |
| `public/js/panels/checkride.js`, `public/css/checkride.css` | The strip, the panel, the flag on replies, the logbook card |
| `~/.pre/checkride/` | `config.json`, `cases.json`, `results.json`, `flags.json`, `logbook.json` |

### Tests

`test/checkride-score.test.js`, `test/checkride-cases.test.js`, `test/checkride.test.js` (the runner, with a stand-in model), `test/checkride-route.test.js`, plus the approval hook in `test/tool-loop.integration.test.js` and the hand-off in `test/router-classify.test.js`.

---

## GUI Management Panels

Every major PRE capability has a dedicated management panel accessible from the sidebar footer. No CLI needed — everything can be configured and monitored visually.

### Sidebar Footer

The sidebar footer starts with the **Checkride strip** (the rating of the model in use; it opens the [Checkride](#checkride) panel), followed by a grid of labelled tiles, each opening a panel on the right, with a status line underneath:

| Tile | Panel | What You Can Do |
|------|-------|-----------------|
| Memory | **Memory Browser** | View, create, search, and delete persistent memories grouped by type |
| Schedule | **Cron Scheduler** | Create, enable/disable, run, and delete scheduled jobs with natural language input |
| Triggers | **Triggers** | Create file watchers and webhooks, enable/disable, view fire counts, delete |
| Indexes | **RAG Indexes** | Index directories, semantic search across documents, manage and delete indexes |
| Plan | **Live Plan** | Follow the steps of the task PRE is working through |
| Workflows | **Workflows** | View saved workflows, inspect steps, replay, delete |
| Agents | **Agent Feed** | Monitor sub-agents, background agents, and cron/trigger runs |
| Live View | **Live View** | Watch PRE operate a desktop app or the browser: the current picture, the element it acted on, each step, and Stop |

Below the tiles: connection status, the Dark/Light toggle (sun/moon), and **Settings** (gear) for the 17 enterprise integrations, MCP servers, and auto-start at login. A green dot on a tile means something is happening in that panel.

### Voice Input (Microphone Button)

The **microphone icon** appears in the chat input area (next to the model selector) when Whisper is installed. It provides push-to-talk voice input:

1. **Hold** the microphone button (or press and hold on mobile)
2. **Speak** your message — the button pulses red while recording
3. **Release** — audio is sent to local Whisper for transcription
4. Transcribed text appears in the input box, ready to send or edit

The microphone button is hidden if Whisper is not installed. Install it with `pip install openai-whisper`.

### Triggers Panel

Click the **lightning icon** to manage event-driven triggers:

- **+ New Trigger** — opens a form with:
  - **Type selector**: File Watcher, Webhook, or Polling
  - **File Watcher fields**: watch path, glob filter (e.g., `*.pdf`)
  - **Webhook fields**: optional shared secret for verification
  - **Polling fields**: services to monitor (GitHub, Gmail, Jira, Slack, Calendar), interval in minutes
  - **Prompt**: the text sent to the model when triggered (supports `{file}`, `{event}`, `{path}`, `{payload}`, `{headers}`, `{services}` variables)
- Each trigger shows: name, type badge, status dot (green=enabled), watch path or webhook endpoint, fire count, last fired time
- **Disable/Enable** toggles without deleting
- **Delete** removes the trigger permanently

### RAG Panel

Click the **search+ icon** to manage document indexes:

- **+ Index Directory** — enter a directory path and optional index name; PRE reads all text files, chunks them, and generates embeddings
- **Semantic Search** — enter a natural language query and optional index name; results show matched content chunks ranked by relevance score
- **Index list** shows all indexes with file counts, chunk counts, and creation dates
- **Delete** removes an index and all its embeddings

Indexing progress is shown inline. Large directories may take 10-30 seconds; incremental re-indexing of unchanged files is instant.

### Memory Browser

Click the **book icon** to browse and manage persistent memories:

- Memories are grouped by type with color coding: **user** (blue), **feedback** (amber), **project** (green), **reference** (purple)
- Click any memory to view its full content, metadata, and age
- **+ New** to create a memory manually with name, type, description, and content
- **Delete** with confirmation
- Modification dates and scope (global/project) displayed on each card

### Cron Scheduler

Click the **clock icon** to manage scheduled jobs:

- **+ New Job** — enter schedule in natural language ("every weekday at 9am"), description, and prompt
- Live preview shows the parsed cron expression and human-readable description
- Each job shows: status dot, description, schedule, run count, last run time
- **Run Now** executes immediately; **Result** opens the output session
- **Enable/Disable** toggles; **Delete** removes the job
- Results are delivered via desktop notification (macOS/Windows), Telegram, and in-browser toast

---

## Microsoft SharePoint Setup

PRE integrates with Microsoft SharePoint via the Microsoft Graph API. One Azure AD app registration serves your entire organization — each user authenticates with their own Microsoft credentials.

### 1. Register an Azure AD App (admin, one-time)

1. Go to [Azure App Registrations](https://portal.azure.com/#blade/Microsoft_AAD_RegisteredApps/ApplicationsListBlade)
2. Click **New registration**
   - **Name:** `PRE - Personal Reasoning Engine` (or any name)
   - **Supported account types:** "Accounts in this organizational directory only" (single-tenant)
   - **Redirect URI:** Select **Web** platform, enter `http://localhost:7749/oauth/microsoft/callback`
3. After creation, note the **Application (client) ID** and **Directory (tenant) ID** from the Overview page
4. Go to **Certificates & secrets** > **New client secret** — copy the **Value** (not the Secret ID)
5. Go to **API permissions** > **Add a permission** > **Microsoft Graph** > **Delegated permissions**:
   - `Sites.Read.All` — Read SharePoint sites
   - `Files.ReadWrite.All` — Read and write files in SharePoint document libraries
   - `User.Read` — Sign in and read user profile
6. Click **Grant admin consent** (requires Global Admin)

### 2. Connect in PRE (each user)

1. Open PRE Web GUI (`http://localhost:7749`)
2. Click the gear icon (Settings) in the sidebar footer
3. Find **Microsoft SharePoint** and click **Setup**
4. Enter:
   - **Tenant ID** — Directory (tenant) ID from the app registration
   - **Client ID** — Application (client) ID from the app registration
   - **Client Secret** — The secret value you created
5. Click **Save & Authorize** — a Microsoft sign-in window will open
6. Sign in with your Microsoft work account and grant the requested permissions
7. The window will close automatically and SharePoint tools become available

### 3. Available Actions

| Action | Description |
|--------|-------------|
| `search` | Search across all SharePoint sites |
| `list_sites` | List available SharePoint sites |
| `list_subsites` | List subsites under a site |
| `list_drives` | List document libraries with storage quota |
| `site_usage` | Aggregate storage usage across all drives |
| `list_files` | Browse files in a drive or folder |
| `get_recent` | Recently modified files in a drive |
| `read_file` | Download and read a file's contents |
| `get_file_metadata` | File details (size, author, dates) without downloading |
| `upload_file` | Upload a file to a SharePoint drive |
| `create_folder` | Create a new folder in a drive |
| `move_file` | Move or rename a file |
| `copy_file` | Copy a file to another location |
| `delete_file` | Delete a file from a drive (requires user confirmation) |
| `list_lists` | List SharePoint lists in a site |
| `get_columns` | Get column schema for a list (field names, types, choices) |
| `list_items` | Read items from a SharePoint list |
| `create_list_item` | Add a new item to a list |
| `update_list_item` | Update fields on an existing list item |
| `get_page` | Read a SharePoint page |

### FAQ

**Do other users in my company need their own app registration?**
No. One Azure AD app registration serves the entire organization. Each user just needs the Tenant ID, Client ID, and Client Secret (shared by IT), then signs in with their own Microsoft account.

**Does the token refresh automatically?**
Yes. PRE automatically refreshes the access token when it expires. You only need to sign in once.

## Image Generation

PRE includes local image generation via ComfyUI + Stable Diffusion XL, running entirely on Apple Silicon GPU. No cloud APIs, no data leaves your machine.

### Setup

Image generation is set up during `install.sh` (Step 8b). If you skipped it, re-run the installer — it will detect existing components and only install what's missing.

**Requirements:** ~8GB disk, Python 3.10-3.13, 48GB+ unified memory recommended

### How It Works

1. Ask PRE to generate an image (e.g., "generate a photo of Twin Lakes Beach at sunset")
2. The `image_generate` tool starts ComfyUI automatically on first use (port 8188)
3. A workflow is submitted with the appropriate parameters for your checkpoint
4. The generated PNG is saved to `~/.pre/artifacts/{date}/` and displayed inline in chat

### Model Options

| Model | Speed | Quality | Resolution |
|-------|-------|---------|------------|
| **Juggernaut XL v9** (default) | ~30-45s | Photorealistic, excellent faces | 1024x1024 |
| **SDXL Turbo** | ~5s | Good for drafts | 512x512 |

Switch models by editing the `checkpoint` field in `~/.pre/comfyui.json`.

### Architecture

ComfyUI runs as a background process, started on-demand by either the CLI or web GUI:

- **CLI** (`pre.m`) — `comfyui_ensure()` starts ComfyUI before generating
- **Web GUI** (`src/tools/image.js`) — `startComfyUI()` spawns the server and polls until ready
- Both write to the same artifacts directory and share `~/.pre/comfyui.json` config
- ComfyUI is **not** started by `pre-launch` — it only runs when needed to save GPU memory

## Auto-Start at Login

PRE can optionally start the web GUI server automatically when you log in, so it's always available at `http://localhost:7749` without manually running anything.

### How It Works

**macOS:** A LaunchAgent (`com.pre.server`) runs `pre-server.sh` at login. The launcher ensures Ollama is running, pre-warms the model into GPU memory, and starts the Node.js server. If the server crashes, launchd restarts it automatically.

**Windows:** A VBScript wrapper in the Startup folder launches `pre-server.ps1` hidden at login. It starts Ollama, pre-warms the model, and runs the Node.js server.

**Linux:** A systemd user service (`~/.config/systemd/user/pre-server.service`) starts the server at login. Managed via `systemctl --user enable/disable pre-server`.

### Enabling Auto-Start

**From the GUI:** Open Settings (gear icon) → scroll to the **System** section → toggle **Start at Login**.

**From the installer:** `install.sh` (macOS), `install.ps1` (Windows), and `install-linux.sh` (Linux) offer to enable auto-start during installation.

**Manually:**

```bash
# Enable
web/pre-server.sh           # Verify it starts correctly first
launchctl load ~/Library/LaunchAgents/com.pre.server.plist

# Disable
launchctl unload ~/Library/LaunchAgents/com.pre.server.plist
rm ~/Library/LaunchAgents/com.pre.server.plist
```

### Management Commands

`pre-server.sh` doubles as a management tool:

```bash
web/pre-server.sh --status   # Check if server and model are running
web/pre-server.sh --stop     # Stop the server (unloads LaunchAgent if active)
```

### Details

- **Plist:** `~/Library/LaunchAgents/com.pre.server.plist`
- **Log:** `~/.pre/server.log`
- **Restart policy:** `KeepAlive` with `SuccessfulExit: false` — launchd restarts on crash but not on clean shutdown
- **Coexistence:** `pre-launch` detects the LaunchAgent-managed server (via PPID=1) and reuses it instead of killing and restarting

---

## Context Window Auto-Sizing

The install script sizes the context window based on memory headroom: total RAM minus model weight size. On Windows and Linux, quantization is VRAM-aware (28+ GB VRAM → q8_0 at ~28 GB; smaller GPUs → q4_K_M at ~15 GB), so systems with smaller GPUs get more RAM headroom and proportionally larger context windows. Linux detects NVIDIA VRAM directly via `nvidia-smi`. The value is written to `~/.pre/context` and read at runtime by the CLI, web GUI, and launcher — no manual sync needed.

| Headroom (RAM − model) | Context Window | Tokens |
|------------------------|---------------|--------|
| 68GB+ | 128K | 131,072 |
| 36–67GB | 64K | 65,536 |
| 20–35GB | 32K | 32,768 |
| 8–19GB | 16K | 16,384 |
| 4–7GB | 8K | 8,192 |

The context window can be overridden by editing `~/.pre/context` directly (any value from 2048 to 262144). Changes take effect the next time the CLI or web GUI starts.

### Where It's Read

| Component | How |
|-----------|-----|
| `web/src/constants.js` | `fs.readFileSync('~/.pre/context')` at require-time |
| `engine/pre.m` | `NSString` file read in `main()` |
| `engine/pre-launch` | Bash `read` for model warmup `num_ctx` |

All three fall back to 131,072 if the file is missing or invalid.

---

## Memory System

PRE has a persistent, file-based memory system shared between the CLI (`pre.m`) and web GUI. Memories survive across sessions and are automatically injected into the system prompt so the model remembers who you are, how you work, and what's going on.

### How It Works

Memories are stored as individual Markdown files in `~/.pre/memory/`, each with YAML frontmatter:

```markdown
---
name: user_role
description: User maintains an open source library
type: user
scope: global
created: 2026-04-09
---

Sam maintains the Example Library project and prefers short code examples.
```

`MEMORY.md` serves as a human-readable index of all memories (auto-maintained).

### Memory Types

| Type | Purpose | Example |
|------|---------|---------|
| **user** | Who the user is — role, preferences, expertise | "Deep Go expertise, new to React" |
| **feedback** | How to work — corrections and confirmed approaches | "Don't mock the database in integration tests" |
| **project** | What's happening — decisions, deadlines, context | "Auth rewrite driven by legal compliance" |
| **reference** | Where to look — external system pointers | "Pipeline bugs tracked in Linear project INGEST" |

### Three Ways to Create Memories

1. **Automatic extraction** — After every ~3 conversation turns, a background LLM pass silently analyzes recent messages and saves anything worth remembering. Most turns produce nothing; the model is instructed to be conservative.

2. **Model-initiated** — Ask the model to "remember that I prefer..." or it may proactively save feedback when you correct its approach. Uses the `memory_save` tool.

3. **Manual via GUI** — Click the memory icon (sidebar footer) to open the browser. Click "+ New" to create a memory with name, type, description, and content.

### Auto-Extraction Performance

Auto-extraction is **throttled to minimize GPU impact**:

- Runs every **3 turns** (not every turn)
- **60-second cooldown** between extractions
- Skipped if user messages are trivially short (<50 chars)
- Skipped if an extraction is already running
- Uses a small token budget (1024 max output)
- Runs fully in the background — never blocks the response

On Apple Silicon M4 Max with Gemma 4 26B, a typical extraction takes 3-8 seconds and runs while the user is reading the response. If you send another message during extraction, your query takes priority — Ollama queues requests, and the next response won't be delayed.

### Age Annotations

When memories are injected into the system prompt, stale memories get a warning:

- **<7 days** — no annotation
- **1-4 weeks** — `[2 weeks old — verify before acting on it]`
- **>30 days** — `[3 months old — may be outdated, verify against current state]`

This prevents the model from confidently acting on information that may have changed.

### Context Injection — Relevance-Ranked Memory

On the first turn of each conversation, memories and experiences are **ranked by semantic relevance** to your query using `nomic-embed-text` embeddings and cosine similarity. This means the system prompt contains the most useful context for the current task, not just the most recent or a fixed ordering.

- **Embedding-based ranking** — each memory is embedded and compared against your message; type bonuses weight feedback (+0.25) and user (+0.15) memories higher
- **Blended experience retrieval** — the top-5 semantically relevant experiences are blended with the top-5 most recent, deduplicated
- **Embedding cache** — memory embeddings are cached to disk (`~/.pre/memory_embeddings.json`) so ranking adds only ~5-15ms overhead on Apple Silicon
- **Fallback** — subsequent tool turns use the standard priority ordering: **feedback** > **user** > **project** > **reference** (up to 30 memories, 30 lines each)

### GUI Memory Browser

The memory icon in the sidebar footer opens a right panel with:

- All memories grouped by type with color coding (blue/amber/green/purple)
- Click any memory to view its full content, metadata, and age
- Create new memories with the "+ New" button
- Delete memories with confirmation
- Modification dates and scope (global/project) displayed on each card

### CLI Compatibility

The web GUI reads and writes the same `~/.pre/memory/` directory as the CLI. Memories created in one are immediately available in the other. Both maintain the `MEMORY.md` index (and the legacy `index.md` for backwards compatibility).

## MCP Server — Use PRE from Claude, Codex, Antigravity, or Any MCP Client

PRE doubles as an MCP (Model Context Protocol) server. This lets frontier models like Claude, GPT, or Gemini delegate execution-heavy tasks to PRE's local Gemma 4 agent instead of burning API tokens on tool loops. The local model handles the grunt work — file searches, multi-step tool chains, email lookups, data gathering — while the frontier model stays focused on complex reasoning and planning.

**Why this matters:** A single Claude conversation that searches files, reads 15 documents, calls 8 tools, and synthesizes results can consume 100K+ tokens at API pricing. Delegating the search/tool phase to PRE costs zero tokens — Gemma 4 runs locally on your Apple Silicon GPU.

### Installation

#### Claude Code (CLI / IDE extensions)

Add PRE to your project-level `.mcp.json` or global settings:

```json
{
  "mcpServers": {
    "pre": {
      "command": "node",
      "args": ["/path/to/pre/web/mcp-stdio.js"]
    }
  }
}
```

Replace `/path/to/pre` with your actual PRE install path (e.g., `~/pre`).

The stdio transport auto-starts Ollama and the PRE server if they're not already running — no need to launch PRE separately.

#### Claude Desktop

Edit `~/Library/Application Support/Claude/claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "pre": {
      "command": "node",
      "args": ["/path/to/pre/web/mcp-stdio.js"]
    }
  }
}
```

Restart Claude Desktop after saving. PRE will appear as an available tool.

#### Other MCP Clients (HTTP transport)

If the PRE server is already running, any MCP client that supports StreamableHTTP can connect directly:

```
POST http://localhost:7749/mcp
```

No additional setup needed — the HTTP transport is always available when the server is running.

### Available MCP Tools

| Tool | Description |
|------|-------------|
| `pre_agent` | Run a full agentic task through PRE's local model with 82 tools. Multi-turn tool loop, zero API cost. |
| `pre_chat` | One-shot query to the local model. No tools, no agent loop — just fast, free LLM reasoning. |
| `pre_memory_search` | Search PRE's persistent memory for context about the user, projects, and preferences. |
| `pre_sessions` | List recent PRE sessions to understand what tasks have been worked on. |

### Teaching Claude When to Delegate

The MCP tool descriptions tell Claude *what* PRE can do. To tell Claude *when* to prefer PRE over doing work itself, add delegation guidance to your `CLAUDE.md`:

```markdown
## Local Agent Delegation (PRE)

You have access to PRE, a local AI agent running Gemma 4 26B with 82 tools
on Apple Silicon. PRE runs at zero token cost. Delegate to PRE (`pre_agent`)
when the task is execution-heavy but not reasoning-heavy:

**Delegate to PRE:**
- File searches, code grep, reading many files to gather context
- Sending emails, creating calendar events, posting to Slack
- Multi-step tool chains (search Jira → cross-reference Confluence → summarize)
- Data gathering and formatting that requires many tool calls
- Running shell commands, system checks, process management
- Searching PRE's memory for user context (`pre_memory_search`)

**Keep for yourself (Claude):**
- Complex reasoning, planning, and architecture decisions
- Code generation requiring deep understanding of large codebases
- Nuanced writing where tone and precision matter
- Tasks requiring your full context window and conversation history
- Anything the user is actively discussing with you interactively

**Use `pre_chat` for:**
- Quick questions you'd otherwise answer yourself but that burn tokens
- Summarization of long text you've already gathered
- Translation, reformatting, or analysis of data

When delegating, be specific in the task description — PRE is an agent, not
a search engine. "Search my email for messages from Jane about the Q3 budget
and summarize what she said" will work. "Email stuff" will not.
```

This snippet goes in any `CLAUDE.md` file — project-level or global. Claude reads it at the start of every conversation and will proactively delegate appropriate tasks.

#### Codex (OpenAI)

Add PRE to your Codex config at `~/.codex/config.toml`:

```toml
[mcp_servers.pre]
command = "node"
args = ["/path/to/pre/web/mcp-stdio.js"]
```

Add delegation guidance to `~/.codex/instructions.md` (global) or `AGENTS.md` (project-level). Codex reads `AGENTS.md` files from the directory hierarchy, the same way Claude reads `CLAUDE.md`.

#### Antigravity (Google)

Add PRE to your Antigravity settings at `~/.gemini/settings.json`:

```json
{
  "mcpServers": {
    "pre": {
      "command": "node",
      "args": ["/path/to/pre/web/mcp-stdio.js"]
    }
  }
}
```

Add delegation guidance to `~/.gemini/GEMINI.md` (global). Antigravity also reads `AGENTS.md` for cross-tool instructions.

#### Automatic Setup

The install script (`install.sh`) auto-detects Claude Desktop, Claude Code, Codex, and Antigravity. It offers to configure MCP and writes delegation instructions to the appropriate file for each tool:

| Tool | MCP Config | Instructions File |
|------|-----------|-------------------|
| Claude Desktop | `claude_desktop_config.json` | `~/CLAUDE.md` |
| Claude Code | `.mcp.json` (manual) | `~/CLAUDE.md` |
| Codex | `~/.codex/config.toml` | `~/.codex/instructions.md` |
| Antigravity | `~/.gemini/settings.json` | `~/.gemini/GEMINI.md` |

### Architecture

```
Claude/GPT (frontier model)
    │
    ├─ Complex reasoning, planning, code generation
    │
    └─ pre_agent("search my email for the invoice")
         │
         PRE Server (localhost:7749)
              │
              └─ Gemma 4 26B + 82 tools
                   ├─ apple_mail.search → 8 results
                   ├─ apple_mail.read → full thread
                   └─ Returns summary to Claude
```

The frontier model sees only the final result — not the intermediate tool calls, screenshots, or token overhead from the agent loop. This is where the cost savings compound: a 15-turn tool loop that would cost ~$2 in Claude API tokens runs for free on local hardware.

### Cost Savings: PRE as a Token-Offloading Engine

We benchmarked 20 tasks across PRE's MCP tools to measure quality and estimate real-world token savings. The results confirm that a significant share of typical AI workloads can be offloaded to local inference at zero marginal cost without sacrificing quality.

#### Benchmark Results (20 tasks, Gemma 4 26B q8_0, M4 Max 128GB)

| Task Type | Tasks | Passed | Avg Quality | Avg Time |
|-----------|-------|--------|-------------|----------|
| **Agent tasks** (tool loops) | 10 | 9/10 | 4.0/5 | 40s |
| **Chat tasks** (delegatable) | 5 | 5/5 | 4.2/5 | 9s |
| **Chat tasks** (frontier-grade) | 5 | 5/5 | 5.0/5 | 37s |

Agent tasks included: system info gathering, file search, process listing, git log, file reading, directory listing, code grep, disk/network checks, memory search, and multi-step file analysis. All used real tools (bash, grep, read_file, system_info, etc.) and returned correct results.

Chat tasks included: summarization, translation, code explanation, data formatting, factual Q&A, architecture design, security review, bug diagnosis, and code generation. Even the "frontier-grade" tasks scored 5/5 — but these were self-contained questions. Where Claude still wins is **in-context reasoning** across your full conversation history and active codebase.

#### Per-Task Token Savings

| Task Type | Tokens (input + output) | Claude Opus Cost | Claude Sonnet Cost | PRE Cost |
|-----------|------------------------|------------------|-------------------|----------|
| Agent task (tool loop) | ~25K + ~2K | $0.53 | $0.11 | **$0.00** |
| Chat task (no tools) | ~2K + ~800 | $0.09 | $0.02 | **$0.00** |

#### Monthly Projection: 10M Tokens/Month User

A user consuming 10M tokens/month (roughly 80% input, 20% output) has a baseline monthly cost of **$270 (Opus)** or **$54 (Sonnet)**. Not all tokens are delegatable — complex reasoning, code generation in active codebases, and interactive debugging should stay with the frontier model. Based on our benchmark data, 20-40% of typical usage is offloadable.

| Delegation Level | Tokens to PRE | Opus Savings | Sonnet Savings |
|-----------------|---------------|--------------|----------------|
| **Conservative (20%)** | 2M | $54/mo ($648/yr) | $11/mo ($130/yr) |
| **Moderate (30%)** | 3M | $81/mo ($972/yr) | $16/mo ($194/yr) |
| **Aggressive (40%)** | 4M | $108/mo ($1,296/yr) | $22/mo ($259/yr) |

For a daily workflow of 5 agent delegations + 15 chat delegations (a moderate pattern), savings are **$3.97/day on Opus** or **$87/month** over 22 work days.

#### What to Delegate vs. Keep

Based on benchmark quality scores:

**Safe to delegate (4-5/5 quality):**
- System checks, disk/network info, process listing
- File reading, searching, grepping across codebases
- Git history, status checks
- Email, calendar, contacts, reminders (native macOS tools)
- Memory lookups and cross-session context
- Summarization, translation, data formatting
- Factual Q&A, code explanations
- Multi-step tool chains (search Jira + read Confluence + summarize)

**Keep for the frontier model:**
- Code generation that touches the active codebase (needs full project context)
- Architecture decisions informed by the conversation history
- Interactive debugging where back-and-forth matters
- Nuanced writing where tone and precision are critical
- Security analysis of code you're actively editing

**The cost compounds:** A 15-turn tool loop where Claude calls bash, reads 8 files, greps 3 directories, and summarizes — that's easily 50K+ tokens. Delegated to PRE, Claude sees only the final 500-token summary. The 50K tokens of tool-loop overhead simply never hit the API.

#### Hardware Amortization

PRE requires Apple Silicon with sufficient unified memory. At moderate delegation (30%, Opus pricing), the **$972/year savings** pays for itself against the incremental hardware cost. For teams of 3-5 engineers sharing a Mac Studio, the economics are even stronger — one machine serves multiple MCP clients simultaneously via Ollama's request queuing.

### Configuration

| Environment Variable | Default | Description |
|---------------------|---------|-------------|
| `PRE_WEB_PORT` | `7749` | Port for the PRE server (MCP endpoints share this) |
| `PRE_MCP_CHILD` | — | Set automatically when stdio transport spawns the server |

---

## Tutorial — Getting the Most Out of PRE

This tutorial walks you through every major feature of PRE using real example prompts. Each section builds on the last, but you can jump to any section that interests you. Copy any prompt below and paste it directly into PRE.

```
  ╔══════════════════════════════════════════════════════════════╗
  ║                                                              ║
  ║     ██████╗ ██████╗ ███████╗    ████████╗██╗   ██╗████████╗ ║
  ║     ██╔══██╗██╔══██╗██╔════╝    ╚══██╔══╝██║   ██║╚══██╔══╝ ║
  ║     ██████╔╝██████╔╝█████╗         ██║   ██║   ██║   ██║    ║
  ║     ██╔═══╝ ██╔══██╗██╔══╝         ██║   ██║   ██║   ██║    ║
  ║     ██║     ██║  ██║███████╗        ██║   ╚██████╔╝   ██║    ║
  ║     ╚═╝     ╚═╝  ╚═╝╚══════╝        ╚═╝    ╚═════╝    ╚═╝    ║
  ║                                                              ║
  ║          Personal Reasoning Engine — Tutorial Guide          ║
  ║                                                              ║
  ╚══════════════════════════════════════════════════════════════╝
```

### Table of Contents

1. [Your First Conversation](#1-your-first-conversation)
2. [Working with Files](#2-working-with-files)
3. [Your Mac, Your Way — Native App Control](#3-your-mac-your-way--native-app-control)
4. [Desktop Automation — Computer Use](#4-desktop-automation--computer-use)
5. [Browser Automation](#5-browser-automation)
6. [Memory — PRE Learns Over Time](#6-memory--pre-learns-over-time)
7. [RAG — Search Your Documents by Meaning](#7-rag--search-your-documents-by-meaning)
8. [Scheduling & Automation](#8-scheduling--automation)
9. [Sub-Agents — Parallel Research](#9-sub-agents--parallel-research)
10. [Cloud Integrations](#10-cloud-integrations)
11. [Artifacts — Interactive Documents](#11-artifacts--interactive-documents)
12. [Live Dashboards — Real-Time Artifacts](#12-live-dashboards--real-time-artifacts)
13. [Background Process Monitor](#13-background-process-monitor)
14. [Voice Interface](#14-voice-interface)
15. [Deep Research Mode](#15-deep-research-mode)
16. [Power User Workflows](#16-power-user-workflows)

---

### 1. Your First Conversation

PRE is a conversational AI that runs entirely on your Mac. Just type naturally.

```
┌─────────────────────────────────────────────────────┐
│  YOU:  What can you help me with?                   │
│                                                     │
│  PRE:  I have 82 tools at my disposal...           │
│        [lists capabilities]                         │
│                                                     │
│  YOU:  Summarize what's in my Downloads folder       │
│                                                     │
│  PRE:  ┌─ Tool: list_dir ──────────┐               │
│        │ ~/Downloads               │               │
│        └───────────────────────────┘               │
│        Your Downloads folder has 47 items...        │
└─────────────────────────────────────────────────────┘
```

**Try these prompts:**

> What's the weather like in my area? Search the web for the current forecast.

> What day of the week was July 4, 1776?

> Explain quantum computing like I'm 10 years old.

> What's running on my Mac right now? Show me the top 10 processes by CPU usage.

**Tip:** PRE auto-generates a session title from your first message. Use the **+ Session** button to start fresh conversations, or **+ Project** to organize them into folders.

---

### 2. Working with Files

PRE can read, write, search, and edit files across your entire system.

```
  ┌──────────────┐      ┌──────────────┐      ┌──────────────┐
  │   read_file  │      │   file_write │      │   file_edit  │
  │              │      │              │      │              │
  │  Read any    │ ──── │  Create new  │ ──── │  Edit with   │
  │  file on     │      │  files from  │      │  surgical    │
  │  your Mac    │      │  scratch     │      │  precision   │
  └──────────────┘      └──────────────┘      └──────────────┘
         │                                           │
         ▼                                           ▼
  ┌──────────────┐                           ┌──────────────┐
  │   glob       │                           │   grep       │
  │              │                           │              │
  │  Find files  │                           │  Search file │
  │  by pattern  │                           │  contents    │
  └──────────────┘                           └──────────────┘
```

**Try these prompts:**

> Find all Python files in my home directory that import pandas.

> Read my ~/.zshrc and suggest improvements for performance.

> Create a shell script at ~/Desktop/cleanup.sh that finds and lists files larger than 100MB in my home directory.

> Search my Documents folder for any file mentioning "quarterly review".

> Find all images on my Desktop that were modified in the last week.

**Advanced file operations:**

> Read my package.json, find all outdated patterns, and update the dependencies section to use ES modules.

> Find every TODO comment in the src/ directory and create a summary report.

> Compare the two most recent log files in /var/log/ and highlight the differences.

---

### 3. Your Mac, Your Way — Native App Control

PRE controls Mail, Calendar, Contacts, Reminders, Notes, and Spotlight directly through macOS — no API keys, no OAuth, no setup. Whatever accounts you have configured on your Mac just work.

```
  ┌─────────┐   ┌──────────┐   ┌──────────┐   ┌───────────┐
  │  Mail   │   │ Calendar │   │ Contacts │   │ Reminders │
  │  ✉️      │   │  📅       │   │  👤       │   │  ☑️        │
  └────┬────┘   └────┬─────┘   └────┬─────┘   └─────┬─────┘
       │             │              │               │
       └─────────────┴──────────────┴───────────────┘
                          │
                    ┌─────┴─────┐
                    │   Notes   │   ┌───────────┐
                    │   📝       │   │ Spotlight │
                    └───────────┘   │  🔍        │
                                    └───────────┘
```

**Email:**

> Check my email for anything from my boss in the last 3 days.

> Draft an email to sarah@example.com about rescheduling our Wednesday meeting to Thursday at 2pm. Keep it professional but friendly.

> Search my email for the latest shipping confirmation and tell me the tracking number.

**Calendar:**

> What's on my calendar today? Include meeting links if available.

> Create a "Dentist Appointment" event on May 5th from 2pm to 3pm at "123 Main St, Suite 200".

> What does my week look like? Flag any conflicts or back-to-back meetings.

**Contacts & Reminders:**

> Find the phone number for John at Acme Corp in my contacts.

> Remind me to submit the expense report by Friday at 5pm with high priority.

> Show me all my incomplete reminders from the "Work" list.

**Notes & Spotlight:**

> Search my notes for anything about the API migration project.

> Create a new note in my "Work" folder titled "Meeting Notes - April 21" with the key discussion points from today.

> Find all PDF documents on my Mac that contain "budget proposal".

---

### 4. Desktop Automation — Computer Use

This is PRE's most powerful feature. It reads the buttons, fields and menus of **any** application and operates them by name — even apps without APIs. When an app shows nothing readable, it takes a screenshot and works by sight instead.

```
  ┌─────────────────────────────────────────────────┐
  │              LOOK → ACT → SEE WHAT CHANGED       │
  │                                                  │
  │   ┌──────────┐    ┌───────────┐    ┌─────────┐ │
  │   │  See the │───>│ Act on it │───>│ What    │ │
  │   │  controls│    │  by name  │    │ changed │ │
  │   └──────────┘    └───────────┘    └────┬────┘ │
  │        ▲                                │      │
  │        └────────────────────────────────┘      │
  │    Risky steps ask you first · Stop anytime     │
  └─────────────────────────────────────────────────┘
```

Open the **Live View** tile in the sidebar to watch each step as it happens.

**Try these prompts:**

> Take a screenshot and describe what's on my screen.

> Open System Settings and navigate to the Wi-Fi section. Tell me what networks are available.

> Open TextEdit, create a new document, and type "Meeting notes for today" as the title.

> Open Finder, navigate to my Downloads folder, and sort the files by date modified.

**Multi-step automation:**

> Open Safari, go to news.ycombinator.com, and tell me the top 5 stories right now.

> Open the Calculator app, compute 15% tip on $86.50, and tell me the result.

> Take a screenshot of my desktop, then open Preview and annotate the screenshot with a red circle around any Finder windows.

**Keyboard shortcuts and combos:**

> Press Cmd+Space to open Spotlight, type "Activity Monitor", and press Enter to launch it.

> In the current window, press Cmd+A to select all, then Cmd+C to copy the text, and paste it into a new note.

**Workflow recording (record once, replay anytime):**

> Start recording a workflow called "morning-setup". Open Mail, Safari, and Slack, then arrange them side by side. Stop recording when done.

> Replay the "morning-setup" workflow.

> Show me all my saved workflows.

---

### 5. Browser Automation

PRE has a built-in headless Chrome browser for web scraping, form filling, and automated browsing.

**Try these prompts:**

> Open the browser, go to https://example.com, and read the page content.

> Navigate to Wikipedia's main page and tell me what today's featured article is about.

> Go to https://httpbin.org/forms/post, fill in the form with test data, and submit it.

> Search Google for "best hiking trails near Portland" and give me the top 5 results with links.

**Data extraction:**

> Navigate to my company's status page and check if all services are operational.

> Go to a recipe site, find a recipe for chocolate chip cookies, and save the ingredients list to a file on my Desktop.

---

### 6. Memory — PRE Learns Over Time

PRE remembers things between conversations. Memories are auto-extracted from your chats or you can save them explicitly. They're searchable by meaning, not just keywords.

```
  ┌────────────────────────────────────────────────┐
  │              MEMORY LIFECYCLE                    │
  │                                                  │
  │  Conversation ──> Auto-Extract ──> Memory Store │
  │       │                               │         │
  │       │          Manual Save          │         │
  │       └──────────────────────────────>│         │
  │                                       │         │
  │  Future Conversations <── Recall <────┘         │
  │                                                  │
  │  Types: user | feedback | project | reference   │
  └────────────────────────────────────────────────┘
```

**Try these prompts:**

> Remember that our team standup is at 9:15 AM Pacific every weekday, and the Zoom link is in the #engineering channel on Slack.

> Remember that I prefer TypeScript over JavaScript and always use strict mode.

> Search my memories for anything about deployment procedures.

> List all my saved memories.

> What do you remember about my work projects?

**The Memory Panel** (book icon in the sidebar footer) lets you browse, search, and manage all memories visually.

**Pro tip:** PRE auto-extracts memories every ~3 conversation turns. The more you chat, the smarter it gets. Memories are age-tracked — PRE knows when it learned something and flags potentially stale information.

---

### 7. RAG — Search Your Documents by Meaning

Local RAG (Retrieval-Augmented Generation) indexes your files and lets you search by concept, not just keywords. Everything stays on your machine.

```
  ┌──────────────┐       ┌──────────────┐       ┌──────────────┐
  │  Your Files  │       │  nomic-embed │       │  Semantic    │
  │              │       │    -text     │       │  Search      │
  │  ~/project/  │──────>│              │──────>│              │
  │  *.md, *.py  │ chunk │  768-dim     │ index │  "How does   │
  │  *.js, *.txt │       │  embeddings  │       │   auth work?"│
  └──────────────┘       └──────────────┘       └──────────────┘
```

**Try these prompts:**

> Index my ~/Documents/notes folder and call the index "my-notes".

> Search my "my-notes" index for anything about project deadlines or milestones.

> Index this Git repository and search for how error handling works.

> List all my RAG indexes and their stats.

> Delete the "old-project" index, I don't need it anymore.

**The RAG Panel** (magnifying glass + icon in the sidebar footer) lets you manage indexes, trigger re-indexing, and search visually.

**Supported file types:** Markdown, Python, JavaScript/TypeScript, JSON, YAML, HTML, CSS, SQL, shell scripts, C/C++/Rust/Go/Java, plain text, and 30+ more.

---

### 8. Scheduling & Automation

PRE can run tasks on a schedule (cron) or react to file changes and webhooks (triggers) — even when you're not at the computer.

```
  ┌─────────────────────────────────────────────────────┐
  │                AUTOMATION ENGINE                      │
  │                                                       │
  │  ┌───────────┐    ┌────────────┐    ┌─────────────┐ │
  │  │   Cron    │    │  Triggers  │    │  Workflows  │ │
  │  │ ⏰ Time   │    │ 📁 Files   │    │ 🔄 Replay   │ │
  │  │  based    │    │ 🌐 Webhooks│    │   recorded  │ │
  │  └─────┬─────┘    └─────┬──────┘    └──────┬──────┘ │
  │        │               │                  │         │
  │        └───────────────┴──────────────────┘         │
  │                        │                             │
  │              ┌─────────▼──────────┐                 │
  │              │  Headless Agent    │                 │
  │              │  (runs in          │                 │
  │              │   background)      │                 │
  │              └─────────┬──────────┘                 │
  │                        │                             │
  │              ┌─────────▼──────────┐                 │
  │              │  Notifications     │                 │
  │              │  macOS + Telegram  │                 │
  │              └────────────────────┘                 │
  └─────────────────────────────────────────────────────┘
```

**Cron jobs — scheduled recurring tasks:**

> Schedule a daily morning briefing at 8am that checks my calendar, unread emails, and any high-priority Jira tickets. Run it Monday through Friday.

> Schedule a job that runs every 6 hours to check disk usage and alert me if any volume is over 80% full.

> List all my scheduled jobs and their next run times.

> Disable the "morning-briefing" cron job — I'm on vacation this week.

**Triggers — react to changes:**

> Create a trigger that watches my ~/Downloads folder. When a new PDF appears, summarize its contents and save the summary to ~/Documents/summaries/.

> Create a trigger that watches the server.log file and alerts me via notification if it detects any ERROR lines.

> Create a webhook trigger called "deploy-notify" that sends me a Slack message when our CI/CD pipeline posts to it.

**The Cron Panel** (clock icon) and **Triggers Panel** (lightning icon) in the sidebar footer let you manage everything visually.

---

### 9. Sub-Agents — Parallel Research

When a task requires deep research, PRE can spawn sub-agents that work autonomously — reading files, searching the web, and gathering data without cluttering your main conversation. Multiple agents run **in parallel** via `spawn_multi` — tool execution (web fetches, file reads, bash commands) runs concurrently. On high-VRAM systems (≥16 GB headroom), the 2-slot inference queue allows background agents to run model inference in parallel with user chat.

```
  ┌──────────────────────────────────────────────────┐
  │            PARALLEL AGENT ARCHITECTURE             │
  │                                                    │
  │  YOU ──> PRE (Main) ──┬──> Agent 1: "Research X" │
  │                       │    (tools run in parallel) │
  │                       ├──> Agent 2: "Research Y" │
  │                       │    (tools run in parallel) │
  │                       └──> Agent 3: "Research Z" │
  │                            (tools run in parallel) │
  │                                                    │
  │  All agents launched via Promise.all — tool I/O   │
  │  runs concurrently. Results sorted by task order. │
  │                                                    │
  │  ┌─ Agent Feed (sidebar) ────────────────────┐   │
  │  │ ◉ Agent 1: Research X — 4 tools — 12.3s  │   │
  │  │ ◉ Agent 2: Research Y — 2 tools — 8.1s   │   │
  │  │ ✓ Agent 3: Research Z — 6 tools — 22.5s  │   │
  │  │                          [Open Session]    │   │
  │  └───────────────────────────────────────────┘   │
  └──────────────────────────────────────────────────┘
```

**Try these prompts:**

> Research the pros and cons of PostgreSQL vs. MySQL for a high-write workload. Spawn agents to investigate each database independently, then synthesize the findings.

> I need a competitive analysis. Spawn agents to research Notion, Obsidian, and Logseq — features, pricing, and user sentiment — then give me a comparison table.

> Spawn an agent to read all the README files in my ~/projects directory and create a summary of what each project does.

**The Agent Feed** (robot icon in the sidebar footer) shows real-time progress, tool usage, and results for all running agents. Each agent gets its own session you can click into for the full transcript.

---

### 10. Cloud Integrations

PRE connects to 17 enterprise services. Configure them in **Settings** (gear icon in the sidebar footer). Each requires a simple API key or OAuth setup.

**GitHub:**

> List my open pull requests on the frontend repo.

> Search GitHub for repositories related to "local AI assistants" with more than 100 stars.

> Show me the latest issues on my project, sorted by most recent.

**Slack:**

> Search Slack for messages about the production deployment in the last 24 hours.

> Send a message to #engineering saying "Deployment complete — all services green."

> Who's been most active in the #support channel this week?

**ServiceNow:**

> Show me my open ServiceNow incidents.

> Search the ServiceNow knowledge base for articles about VPN setup.

**Jira:**

> Show me all Jira tickets assigned to me that are in "In Progress" status.

> Create a new Jira bug report: "Login page crashes on Safari 17 when using SSO". Set priority to High.

> What tickets were completed in the current sprint?

**Linear:**

> List my active Linear issues sorted by priority.

> Create a Linear issue in the Backend project: "Add rate limiting to the /api/search endpoint."

**Figma:**

> Show me the file structure of our Design System Figma file.

> Export the "Hero Section" component from our landing page Figma file as a PNG.

> Post a comment on the login screen frame: "The spacing between the input fields needs to match the 8px grid."

**Zoom:**

> What Zoom meetings do I have scheduled this week?

> Create a Zoom meeting for Thursday at 3pm called "Sprint Planning" with a 60-minute duration.

**Asana:**

> List all tasks assigned to me in the "Q2 Launch" Asana project.

> Create a new task: "Update API documentation for v2 endpoints" in the Engineering project, due next Friday.

**SharePoint:**

> Search SharePoint for documents about "onboarding procedures".

> List the files in our team's shared drive.

---

### 11. Artifacts — Interactive Documents

PRE can create rich, interactive HTML documents — dashboards, visualizations, games, and reports — that open directly in your browser. For dashboards that need **live data**, see the next section on Live Dashboards.

**Try these prompts:**

> Create an interactive HTML dashboard showing a sample project timeline with milestones, progress bars, and status indicators. Make it visually stunning.

> Build a simple Pomodoro timer as an HTML artifact with start/pause/reset buttons, a circular progress indicator, and sound notifications.

> Create an HTML artifact that visualizes the Fibonacci sequence as a spiral using SVG.

> Generate a professional project status report as a formatted HTML document with charts, RAG status indicators, and an executive summary.

**Image generation (requires ComfyUI):**

> Generate an image of a serene Japanese garden at sunset with cherry blossoms, painted in watercolor style.

> Create a photorealistic image of a modern home office with warm lighting, a standing desk, and large monitors.

**Document export:**

> Create a Word document summarizing our meeting notes with action items and owners.

> Export the current conversation as a PDF.

---

### 12. Live Dashboards — Real-Time Artifacts

Static artifacts are great for reports, but sometimes you want a dashboard that stays current. Live artifacts use PRE's built-in data endpoints to fetch real-time information from your Mac and auto-refresh on an interval.

```
  ┌───────────────────────────────────────────────────────┐
  │              LIVE ARTIFACT ARCHITECTURE                 │
  │                                                         │
  │  ┌─────────────┐     ┌──────────────┐                 │
  │  │ HTML        │     │ PRE Server   │                 │
  │  │ Artifact    │────>│ /api/live/*  │                 │
  │  │ (in iframe) │     └──────┬───────┘                 │
  │  └──────┬──────┘            │                          │
  │         │             ┌─────▼──────┐                   │
  │         │             │ macOS Apps │                   │
  │   Auto-refresh        │ Calendar   │                   │
  │   every 60s           │ Mail       │                   │
  │                       │ Reminders  │                   │
  │                       │ System     │                   │
  │                       └────────────┘                   │
  └───────────────────────────────────────────────────────┘
```

**Available live data endpoints:**

| Endpoint | What It Returns |
|----------|-----------------|
| `/api/live/calendar` | Today's events from all calendar accounts |
| `/api/live/calendar/week` | This week's events |
| `/api/live/mail?count=N` | Recent emails (default 10) |
| `/api/live/reminders` | All pending reminders |
| `/api/live/system` | CPU, memory, disk, uptime |
| `/api/live/sessions` | Recent PRE sessions |

**Try these prompts:**

> Create a live morning dashboard that shows my calendar for today, my 5 most recent emails, and pending reminders. Auto-refresh every 60 seconds. Include a manual refresh button and a "last updated" timestamp.

> Build a live system health board showing CPU, memory, and disk usage. Update every 30 seconds. Use color-coded indicators: green for healthy, yellow for warning, red for critical.

> Create a live work dashboard with this week's calendar events in a table, my recent PRE sessions, and system stats. Style it with a clean white background and serif headings. Refresh every 2 minutes.

**Example: What PRE generates for a live dashboard request**

When you ask for a live dashboard, PRE creates an HTML artifact with JavaScript that calls the live endpoints:

```
  ┌─────────────────────────────────────────────────────┐
  │  📅  Today — Tuesday, April 22                        │
  │ ┌─────────────────────────────────────────────────┐ │
  │ │ 9:00  Team standup          (Zoom)              │ │
  │ │ 11:30 Lunch with Sarah      (Main St Cafe)      │ │
  │ │ 2:00  Sprint review         (Conference Room B)  │ │
  │ └─────────────────────────────────────────────────┘ │
  │                                                       │
  │  ✉️  Recent Email                                      │
  │ ┌─────────────────────────────────────────────────┐ │
  │ │ From: boss@company.com — Q3 Planning Docs       │ │
  │ │ From: hr@company.com — Benefits Enrollment      │ │
  │ │ From: jira@atlassian.net — PROJ-1234 updated   │ │
  │ └─────────────────────────────────────────────────┘ │
  │                                                       │
  │  ☑️  Reminders                                         │
  │ ┌─────────────────────────────────────────────────┐ │
  │ │ □ Submit expense report (due Friday)            │ │
  │ │ □ Review PR #42                                  │ │
  │ └─────────────────────────────────────────────────┘ │
  │                                                       │
  │  Last updated: 2:34 PM     [🔄 Refresh]              │
  └─────────────────────────────────────────────────────┘
```

The artifact fetches live data from each endpoint, parses the response, and renders styled HTML. Because it's served from the same origin (localhost:7749), there are no CORS issues. The auto-refresh interval keeps it current — leave it open in a browser tab and it becomes a persistent status display.

**Pro tip:** Combine live dashboards with cron jobs for a complete monitoring setup. Schedule a cron job to check for critical conditions, and use a live dashboard for at-a-glance status throughout the day.

---

### 13. Background Process Monitor

Sometimes you need to run a long command — a build, a log tail, a dev server — but you don't want it to block the conversation. The Background Process Monitor lets you start processes, continue chatting, and check their output whenever you want.

```
  ┌──────────────────────────────────────────────────┐
  │           BACKGROUND PROCESS MONITOR               │
  │                                                    │
  │  YOU: "Start monitoring npm run build"             │
  │       ──> mon_1 started (PID 12345)               │
  │                                                    │
  │  YOU: "Meanwhile, search for auth middleware..."    │
  │       ──> PRE works on your question               │
  │                                                    │
  │  YOU: "How's the build going?"                     │
  │       ──> monitor read mon_1                       │
  │       ┌──────────────────────────────────────┐    │
  │       │ [stdout] Compiling 47 modules...     │    │
  │       │ [stdout] Build complete in 23.4s     │    │
  │       │ Monitor: exited (code 0)             │    │
  │       └──────────────────────────────────────┘    │
  └──────────────────────────────────────────────────┘
```

**Try these prompts:**

> Start a monitor running `tail -f /var/log/system.log` and call it "system-log". I'll check it in a minute.

> Start monitoring `cd ~/projects/api && npm run build` — name it "api-build".

> Read the latest output from monitor mon_1.

> How many lines has mon_1 captured? Show me the last 50 lines.

> List all my active monitors.

> Stop the system-log monitor.

**Real-world workflow:**

> Start a monitor for `cd ~/projects/web && npm run dev` — call it "dev-server". Then, in a separate conversation, help me debug the login page. I'll check the server logs if I hit any errors.

---

### 14. Voice Interface

If Whisper is installed, PRE can listen to you speak and respond with voice. The microphone button appears in the chat input area.

**How it works:**

```
  ┌───────────┐      ┌──────────────┐      ┌───────────┐
  │ Hold mic  │      │  Whisper     │      │  PRE      │
  │ button    │─────>│  (local STT) │─────>│  processes│
  │ & speak   │      │  on your Mac │      │  & replies│
  └───────────┘      └──────────────┘      └─────┬─────┘
                                                   │
                                            ┌──────▼──────┐
                                            │  macOS say  │
                                            │  (TTS)      │
                                            │  speaks the │
                                            │  response   │
                                            └─────────────┘
```

**Try these prompts (type or speak):**

> Read this text aloud: "Good morning! Here's your daily briefing."

> What voices are available for text-to-speech?

> Speak my calendar events for today.

**All audio is processed locally** — nothing leaves your machine. No cloud transcription services, no recordings sent anywhere.

---

### 15. Deep Research Mode

For questions that need many sources, toggle **Deep Research** (the flask icon next to the send button) and ask. PRE then works through four steps and shows its progress in a card:

1. **Outline** — the report's title, its sections and the web searches for each.
2. **Gather** — for each section it searches, opens the best results (pages built with JavaScript are rendered) and takes notes from each page. A section it finds nothing readable for is marked and left out.
3. **Write** — each section is drafted from its notes, checked against them and revised.
4. **Assemble** — an HTML report (summary, key findings, contents, sections, numbered sources) and a PDF, saved as artifacts.

Every number in the text links to a page that was actually read; the report ends with how it was made and what could not be read. If no source can be read at all, the run stops and says why instead of writing a report. **Stop** ends a run at any point.

The work is sized to the model's context window: about 4 sections from 3 pages each at 8K, up to 8 sections from 5 pages each at 96K and above. It works with any model PRE is set to (Ollama, llama.cpp, LM Studio, an API endpoint). Expect 5 to 30 minutes depending on the model's speed.

If a frontier CLI (Claude Code, Codex, Gemini) is installed, a menu on the flask lets it write the report from PRE's notes instead of PRE's model; if that CLI fails, PRE's model writes it. The menu is not shown when no such CLI is installed.

**Try these prompts in Deep Research mode:**

> What are the current best practices for securing a Node.js REST API in 2026? Cover authentication, rate limiting, input validation, and dependency management.

> Research the history of the Scotts Valley, CA area — from the indigenous peoples to the present day tech industry. Include key dates and events.

> Analyze the architectural patterns used in large-scale local-first applications. Compare CRDTs, event sourcing, and operational transforms.

**Frontier AI delegation** (the dropdown next to the send button, shown only when a frontier CLI is installed):

If you have Claude, Codex, or Gemini CLI installed, PRE can delegate complex reasoning tasks to frontier models while handling all local execution itself:

> [Delegate to Claude] Review this code architecture and suggest improvements for scalability.

> [Delegate to Gemini] Write a comprehensive technical specification for a real-time collaboration feature.

---

### 16. Power User Workflows

These prompts combine multiple features into real-world workflows.

**Morning startup routine:**

> Check my calendar for today, summarize any unread emails flagged as important, list my top-priority Jira tickets, and check if any cron jobs ran overnight. Give me a concise briefing.

**Project onboarding:**

> Index the entire ~/projects/new-app repository with RAG. Then search it for the main entry point, database schema, and authentication flow. Give me a developer onboarding summary.

**Automated documentation:**

> Read all the source files in src/tools/, identify every exported function, and create a comprehensive API reference document as an HTML artifact with a table of contents.

**System health check:**

> Check disk usage on all volumes, list the top 20 processes by memory, check if my Time Machine backup ran in the last 24 hours, and verify my network connectivity. Format as a system health report.

**Meeting preparation:**

> Search my email for the latest messages from the product team. Check my calendar for any meetings with them this week. Search Confluence for their latest project spec. Summarize everything so I'm prepared for tomorrow's meeting.

**End-of-day wrap-up:**

> Summarize what I worked on today based on our conversation history. Create a reminder for tomorrow's top priorities. Draft a standup update for Slack with what I accomplished and what's planned for tomorrow.

---

### GUI Quick Reference

```
  ┌────────────────────────────────────────────────────────────────┐
  │ SIDEBAR FOOTER — Your Control Center                           │
  │                                                                │
  │  ┌──────────────────────────────────────────────────────┐     │
  │  │ [Memory]  [Schedule]  [Triggers]  [Indexes]          │     │
  │  │ [Plan]    [Workflows] [Agents]    [Live View]        │     │
  │  ├──────────────────────────────────────────────────────┤     │
  │  │ ● Connected                     [Theme ☀/☾] [⚙ ]     │     │
  │  └──────────────────────────────────────────────────────┘     │
  │                                                                │
  │  Memory    — Browse, search, and manage saved memories         │
  │  Schedule  — Create and manage scheduled recurring tasks       │
  │  Triggers  — Set up file watchers and webhook listeners        │
  │  Indexes   — Manage document indexes and semantic search       │
  │  Plan      — Follow the steps of the current task              │
  │  Workflows — View, replay, and manage recorded workflows       │
  │  Agents    — Monitor sub-agents and background jobs            │
  │  Live View — Watch PRE operate an app; Stop at any time        │
  │  ⚙ Settings — Configure cloud integrations and preferences     │
  └────────────────────────────────────────────────────────────────┘
```

---

## Architecture

```
server.js                  Express + WebSocket + MCP server (routes in src/routes/)
mcp-stdio.js               MCP stdio transport (auto-starts server + Ollama)
pre-cli.js                 Terminal chat client: same agent and tools as the GUI, over WebSocket
pre-open.js                What the app icons run: open PRE, or switch to its window (gui | terminal)
launchers/                 install-launchers.sh / .ps1 (put the icons in place), pre-app.ps1, PRE Terminal.app
pre-computer.js            Desktop control from a terminal; bridge for the macOS CLI (--bridge)
pre-host-bridge.js         The host bridge's helper: gives a PRE in a container this computer's desktop
pre-server.sh              Headless launcher for LaunchAgent auto-start (--status, --stop)
src/
  ollama.js                Inference client: Ollama NDJSON + OpenAI/Azure SSE + Anthropic SSE + llama.cpp
  llamacpp.js              llama.cpp server lifecycle manager (start/stop/health)
  llamacpp-model.js        GGUF model resolver (Ollama store + direct paths)
  grammar.js               GBNF grammar builder (JSON Schema → grammar for llama.cpp)
  inference-queue.js       2-slot inference queue (user priority + background agents/cron)
  sessions.js              JSONL read/write + project management
  tools.js                 Tool dispatcher + execution loop + calibration recording
  tools-defs.js            82 tool definitions for Ollama
  context.js               System prompt builder (stable prefix + dynamic suffix for KV cache)
  memory.js                Enhanced memory system (save, extract, age, context injection)
  mcp-server.js            MCP server definition (pre_agent, pre_chat, pre_memory_search, pre_sessions)
  terminal-client.js       pre-cli: options, WebSocket conversation, y/N confirmations, Ctrl-C to stop
  app-launcher.js          pre-open: start the server if needed, show or raise the window, open a terminal
  desktop.js               Where the desktop tools run: this machine, the user's computer (host bridge), or nowhere
  host-bridge.js           Host bridge, server side: the /host-bridge routes, calls, confirmations
  host-bridge-agent.js     Host bridge, helper side: connect, prove, serve the desktop tools, reconnect
  host-bridge-proto.js     Host bridge: token, proofs, signed events, file locations
  host-bridge-service.js   Host bridge: the login item per system (LaunchAgent, XDG autostart, Startup script)
  host-bridge-cli.js       pre-host-bridge: --check, --setup, --install, --status, --stop, --uninstall
  tool-outcome.js          One rule for "did this tool call fail" (server, page and terminal chat agree)
  argus.js                 Interactive session companion (event observation, goal-aware reactions, reply-to-Argus)
  connections.js           Connection management, provider config (Ollama/llama.cpp/remote), OAuth
  platform.js              Cross-platform abstraction (IS_WIN, IS_MAC, shell, clipboard, TTS, etc.)
  constants.js             MODEL_CTX (from ~/.pre/context), paths
  triggers.js              Event-driven trigger engine (file watchers, webhooks, polling)
  custom-tools.js          Dynamic virtual tool system (create, execute, manage runtime tools)
  experience.js            Experience ledger (lessons learned, semantic retrieval)
  router.js                Multi-model router (fast/standard/frontier tier classification) [2.0]
  background-agents.js     Autonomous background agents with Smart Interrupt [2.0]
  training.js              Training data export (ChatML/Alpaca/ShareGPT/DPO) [2.0]
  calibration.js           Calibrated self-knowledge (12 categories, confidence) [2.0]
  skills.js                Skill auto-discovery, behavioral guidance, progressive disclosure [2.0]
  knowledge-graph.js       Entity-relationship graph (extraction, traversal, context injection) [2.0]
  escalation.js            Per-message eGPU escalation router (mac→tinygrad, win/linux→2nd Ollama model) [2.0]
  tool-tiers.js            Tool domains loaded on demand (request_tools)
  compression.js           Conversation compaction
  context-window.js        The model's real context window, asked of the model server
  research.js              Deep Research: outline, gather, write, review, assemble
  checkride.js             Checkride: test set from history, runs, ratings, squawks, logbook
  checkride-cases.js       Sessions and transcripts → cases and squawks
  checkride-score.js       Compares two steps by what they do; judges a squawk
  routes/                  Express Router modules (extracted from server.js)
    sessions.js            Session CRUD + switch
    memory.js              Memory CRUD + search
    cron.js                Cron job management
    triggers.js            Trigger management
    connections.js         Connection config + OAuth
    providers.js           Model provider settings
    intelligence.js        Router, calibration, skills, knowledge graph, training, GPU, tinygrad
    integrations.js        MCP, custom tools, quick actions, onboarding
    dashboard.js           Dashboard + tutorial
    system.js              Health, platform info, voice
    media.js               RAG, workflows, artifacts, images
    live-data.js           Live data + research agents
    mcp-api.js             MCP server HTTP endpoints
    task-state.js          The live plan: read and edit it from the Plan panel
    checkride.js           Checkride: test set, runs, ratings, squawks, logbook, settings
  tools/
    bash.js                Shell execution (stderr capture)
    files.js               read_file, list_dir, glob, grep, file_write, file_edit
    web.js                 web_fetch, web_search (Brave API)
    web-reader.js          Page reader behind web_fetch (stealth-siphon adapter, settings, address rules)
    memory.js              save, search, list, delete
    system.js              17 system tools (info, processes, clipboard, etc.)
    artifact.js            Interactive HTML artifacts
    export.js              Artifact sharing (PDF, PNG, self-contained HTML via Puppeteer)
    mail.js                Email (macOS: Mail.app via AppleScript; Windows: Outlook COM)
    calendar.js            Calendar (macOS: Calendar.app via EventKit/Swift; Windows: Outlook COM)
    contacts.js            Contacts (macOS: Contacts.app via AppleScript; Windows: Outlook COM)
    spotlight.js           File search (macOS: Spotlight/mdfind; Windows: Windows Search)
    reminders.js           Reminders/Tasks (macOS: Reminders.app via EventKit/Swift; Windows: Outlook Tasks COM)
    notes.js               Notes (macOS: Notes.app via AppleScript; Windows: local markdown files)
    computer-win32.js      Windows desktop automation helpers (PowerShell + .NET)
    computer-linux.js      Linux pointer, keyboard and screenshots (xdotool, scrot)
    eds-linux.js           Linux calendar, contacts and tasks (Evolution Data Server)
    browser.js             Headless Chrome automation (Puppeteer)
    data-view.js           Interactive tables (data_view)
    image.js               ComfyUI image generation (SDXL/Juggernaut XL)
    document.js            Document export (txt, xml, docx, xlsx, pdf)
    google.js              Gmail, Google Drive, Google Docs
    telegram.js            Telegram Bot API
    github.js              GitHub REST API
    jira.js                Jira Server REST API v2
    confluence.js          Confluence Server REST API
    servicenow.js          ServiceNow REST API (incidents, knowledge base, changes, problems, requests)
    smartsheet.js          Smartsheet REST API 2.0
    slack.js               Slack Web API
    sharepoint.js          Microsoft SharePoint (Graph API)
    computer.js            Computer Use — element-level desktop control + pixel fallback
    ui-automation.js       Accessibility facade: outline, element numbering, risk rules
    computer-spec.js       The computer tool's definition and prompt text (web GUI and CLI share it)
    computer-bridge.js     pre-computer: JSON-lines bridge, one-off commands, interactive prompt
    desktop-local.js       The desktop tools on this machine (what the host bridge's helper runs)
    native/                Helpers: pre-ax.swift (macOS), pre-uia.ps1 (Windows), pre-atspi.py (Linux)
    linear.js              Linear GraphQL API
    zoom.js                Zoom REST API (S2S OAuth)
    figma.js               Figma REST API
    asana.js               Asana REST API
    dynamics365.js         Dynamics 365 / Dataverse Web API
    cron.js                Scheduled task management
    delegate.js            Frontier AI delegation (Claude, Codex, Gemini)
    agents.js              Sub-agent spawning (parallel via Promise.all)
    monitor.js             Background process monitor (start, read, stop, list)
    rag.js                 Local RAG (directory indexing + semantic search)
    voice.js               Voice interface (Whisper STT + TTS: macOS say / Windows SAPI)
    workflow.js            Workflow capture and replay (Computer Use sequences)
public/
  index.html               SPA shell
  manifest.webmanifest     Lets Chrome and Edge install PRE as an app
  icons/                   The app icon at every size (PNG, .ico), made by ../scripts/gen-icons.js
  fonts/                   Calendas Plus (regular, italic, bold)
  css/                     8 stylesheets (base, themes, chat, sidebar, components, animations, computer, checkride)
  js/
    pre-state.js           Shared state namespace (window.PRE) + event bus + utilities
    app.js                 Core: init, WebSocket, chat, sidebar, session management
    ws.js                  WebSocket client
    chat.js                Chat rendering
    markdown.js            Markdown parser
    themes.js              Dark/Light theme toggle
    panels/                Per-panel IIFE modules (15 files, incl. live-view.js)
      checkride.js         Checkride: strip, panel, flag on replies, logbook card
      settings.js          Provider config, MCP, router, autostart
      cron.js              Cron scheduler + NL-to-cron parser
      dashboard.js         Dashboard, tutorial, onboarding
      agent-feed.js        Agent activity feed, background agent tracking
      triggers.js          Event-driven trigger management
      argus.js             Session companion panel
      quick-actions.js     Quick action buttons + editor
      memory.js            Memory browser
      rag.js               RAG index management
      workflows.js         Workflow capture/replay panel
      voice.js             Voice input panel
```

## Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `PRE_WEB_PORT` | `7749` | Server port |
| `PRE_CWD` | `$HOME` | Working directory for tools |
| `PRE_PORT` | `11434` | Ollama server port |

## Themes

Switch between themes with the sun/moon button in the sidebar footer.

- **Dark** — `#0a0a0a` background, blue primary, clean and minimal
- **Light** — `#fafafa` background, blue primary, bright and readable

## Key Design Decisions

1. **Context window must match across CLI and Web GUI** — both read `~/.pre/context` at startup so the `num_ctx` value stays in sync; a mismatch triggers a 300s+ Ollama model reload
2. **Vanilla JS, no framework** — local tool, one user, loads instantly, no build step
3. **Credentials stay server-side** — API keys never sent to the browser
4. **Tool execution server-side** — security, CORS, file system access
5. **Session format compatibility** — CLI and web can interleave on the same session files
