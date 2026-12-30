# Operating PRE

[Install](../README.md#install-pre) · [Web app guide](../web/README.md) · [Tool catalog](TOOLS.md) · [Data and permissions](../README.md#what-you-control)

This guide covers the standalone server. If you installed [Holon Desktop](https://github.com/sunkencity999/holon), manage that copy of PRE through Holon. Its container, mounted storage, access to the desktop and release version can differ from a standalone checkout.

## Find the right client

### Cross-platform terminal

Use the [terminal client](../web/src/terminal-client.js) from the root of an installed checkout. It connects to the web server and can start it if needed.

```sh
node web/pre-cli.js --help
node web/pre-cli.js --new
```

| In the terminal | What it does |
| --- | --- |
| `/session` | Show the current session ID. Pass it to `--session` to resume. |
| `/new` | Start a fresh conversation. |
| `/computer` | Check whether desktop control is available. |
| `/compact` | Summarize older messages to recover context. Save any exact passages you need first. |
| Ctrl+C | Stop the current run. |
| `/quit` | Leave the client. |

For a single prompt, use `node web/pre-cli.js -p "List the available tools"`. Add `--no-start` to require a running server. The single-prompt mode declines confirmation requests by default. **`--yes` approves them automatically**, including in interactive mode.

### Native macOS CLI

The [native CLI](../engine/pre.m) and its [launcher](../engine/pre-launch) come from PRE’s original Mac implementation. If you use `pre-launch`, the commands below apply there. Use the shorter list above for `node web/pre-cli.js`.

Type `/help` for the full list, or `/help <topic>` for detailed guides.

#### Chat & Input

| Command | Description |
|---------|-------------|
| *(type a message)* | Send to the model |
| `!command` | Run a shell command (output stays local) |
| `/edit` | Open `$EDITOR` for multi-line prompts |
| `/file <path>` | Attach a file to next message |
| `/run <cmd>` | Run a command, optionally feed output to model |

#### Session Management

| Command | Description |
|---------|-------------|
| `/new` | Fresh session in current channel |
| `/sessions` | List all saved sessions |
| `/resume <id>` | Resume a previous session |
| `/rename <name>` | Name the current session |
| `/rewind [N]` | Remove last N turns (default: 1) |
| `/save <path>` | Save last response to a file |
| `/export [path]` | Export conversation to markdown |
| `/summary` | Model-generated session summary |

#### Navigation & Project

| Command | Description |
|---------|-------------|
| `/cd <path>` | Change directory (re-detects project) |
| `/ls [path]` | List directory |
| `/tree [path]` | Directory tree (depth 3) |
| `/project` | Show detected project info |
| `/channel [name]` | List or switch channels |

#### Memory & Status

| Command | Description |
|---------|-------------|
| `/memory [query]` | List or search memories |
| `/forget <query>` | Delete a memory |
| `/context` | Context window usage bar |
| `/status` | Current state overview |
| `/stats` | Detailed session statistics |
| `/undo` | Revert last file change |
| `/think` | Toggle reasoning visibility |
| `/name <name>` | Rename your agent |
| `/computer` | Desktop control status (is the `computer` tool available, and if not, why) |
| `/pdf [title]` | Export artifact to PDF |

#### Scheduling

| Command | Description |
|---------|-------------|
| `/cron add <schedule> <prompt>` | Schedule a recurring task |
| `/cron list` | List all scheduled tasks |
| `/cron rm <id>` | Remove a scheduled task |

#### Project instructions and channels

The native CLI walks up the directory tree to identify a project using markers such as `.git`, `package.json`, `pyproject.toml`, `Cargo.toml`, `go.mod` and `PRE.md`. It reads instructions from `PRE.md` in the **current working directory** when the file is under 8 KiB. Launch from the directory containing the instructions. Review files from unfamiliar projects before including them in a prompt.

```markdown
# Field inventory
Store percentages as whole numbers.
Keep equipment IDs unchanged in reports.
Run the inventory tests before updating the sample report.
```

Use `/project` to see the detected project and `/channel` to list its conversation threads. For example, `/channel inventory` and `/channel repairs` keep separate conversations for the same project. The web app has a separate **Projects** interface for organizing sessions.

## Model and task settings

[Setup and provider flags](../web/README.md#where-the-model-runs) cover Ollama, llama.cpp, LM Studio and API endpoints. From the repository root, `node web/setup-provider.js --show` reports the active configuration. Keep addresses, tokens and private model names out of public logs.

| Server setting | Purpose |
| --- | --- |
| `PRE_WEB_PORT` | Web and MCP HTTP server port. The default is `7749`. |
| `PRE_PORT` | Ollama port for the web launcher. The default is `11434`. |
| `PRE_CWD` | Starting directory for tools. This does not restrict filesystem access. |
| `PRE_REQUIRE_AUTH=1` | Enable [bearer authentication](../web/src/auth.js). Keep the token and authenticated launch URL private. |
| `PRE_DESKTOP=0` | Suppress desktop tools for a headless installation. |
| `PRE_TASK_STATE=1` | Enable the [per-session plan](../web/src/routes/task-state.js) and its constraints. |

Set these in the environment of the process that starts the server. If another instance is already answering on the port, a launcher may simply open it. Finish active work before restarting. For the Unix launcher, `./web/pre-server.sh --status` checks the running instance.

### A model seems to be behaving differently

1. **Check the active provider.** A client connected to another PRE instance can show a different model, session list or memory store. Look at [server status](../web/src/routes/system.js) and the port first.
2. **Check context.** `GET /api/status` reports `model_ctx` and `model_ctx_source`. A loaded context reported by the server can differ from an advertised maximum. A remembered size or a fallback is an estimate. Confirm the loaded size at the model server before increasing a limit.
3. **Check routing.** [Router settings](../web/src/router.js) in `~/.pre/router.json` include `enabled`, `fast_model`, `frontier_enabled` and `auto_escalate`. A fast route needs a usable fast model. The frontier tier is off by default. Review where a handoff will send the prompt before enabling it.
4. **Check generation settings.** [Provider traits](../web/src/inference.js) distinguish local addresses from metered endpoints. They also gate temperature, top-p and reasoning controls. A server may accept a field and ignore it. Compare completed tasks and tool errors as well as generation speed.
5. **Retest one specific decision.** In [Checkride](../web/README.md#checkride), choose the same cases for both models. Inspect the proposed action when the scores differ. A new failure might mean an old expectation needs review.

## Running recurring work

Start with a read-only prompt in a disposable folder. Check the result once in chat. Then open **Schedule**, add the prompt, review the interpreted time and try **Run Now**. Open the output session under **Result** before leaving the job enabled.

- [Schedules](../web/src/routes/cron.js) run by time. [Triggers](../web/src/routes/triggers.js) react to events such as file changes. Both need a running server.
- [Background agents](../web/src/background-agents.js) can checkpoint turns and requeue interrupted work. Before retrying an interrupted job, check the destination. A file write or external action may already have completed.
- The [Telegram receiver](../web/src/telegram-receiver.js) is an optional remote entry point. Treat the bot as a route into the agent. Review who can reach it before configuring a token. Telegram receives the messages and responses.
- For interactive desktop control, review [permissions, stopping and recovery](../web/README.md#safety). A GUI workflow depends on the current app, window and account. Recheck those before replay.

## What PRE remembers

| Record | Inspect it when… | Implementation |
| --- | --- | --- |
| Sessions and artifacts | You need the original conversation or a file it produced. | [Session store](../web/src/sessions.js) |
| Memory and age | A saved preference changed or a reference needs checking. | [Memory](../web/src/memory.js) and [Chronos](../web/src/chronos.js) |
| Experience | A similar task went wrong before and you want the recorded lesson. | [Experience ledger](../web/src/experience.js) |
| Graph | You want to inspect the connections PRE inferred between entities. | [Knowledge graph](../web/src/knowledge-graph.js) |
| Skills | A repeated sequence became a reusable tool or started needing more corrections. | [Skills](../web/src/skills.js) and [custom tools](../web/src/custom-tools.js) |
| Calibration | You want a summary of observed outcomes by kind of tool. | [Calibration](../web/src/calibration.js) |
| Checkride | You want to replay a decision against a model without taking the action again. | [Cases](../web/src/checkride-cases.js) and [scoring](../web/src/checkride-score.js) |

Use the **Memory** panel to inspect, add or remove memories. Deleting a memory can leave the original transcript, exported files and other records intact. If you move machines, preserve the entire private data folder and verify any paths, external credentials and model connections on the destination.

## MCP client

PRE can [offer tools to another assistant](../web/README.md#mcp-server) or [connect to a tool server](../web/src/mcp.js). For the latter, the client reads `.pre/mcp.json` under the server process’s `HOME`. The following example illustrates the file format. Replace the placeholder address with a server you trust.

```json
{
  "servers": {
    "inventory": {
      "url": "https://inventory.example.org/mcp"
    }
  }
}
```

For a local stdio server, use `command`, `args` and optional `env` in place of `url`. A local process can inherit PRE’s environment. Check what it runs and what data it receives. A remote server receives the arguments sent to its tools.

## Hooks

[Hooks](../web/src/hooks.js) execute commands around tool calls. The server reads a `hooks` array from `.pre/hooks.json` under its process’s `HOME`. Entries specify an `id`, `event`, `tool`, `command` and options such as `enabled`, `timeout` and `can_block`.

- A `pre_tool` hook with `can_block` enabled can stop the call if the command fails.
- A `post_tool` hook runs after execution. It cannot reverse a completed action.
- `PRE_HOOK_EVENT`, `PRE_TOOL_NAME`, `PRE_TOOL_ARGS`, `PRE_SESSION_ID` and `PRE_CWD` describe the call. `PRE_TOOL_OUTPUT` may contain a truncated result. Treat arguments and output as private, untrusted input. Avoid recording them wholesale.

## Server reference

These are read endpoints for a running standalone instance. Use the same authentication as the server. Review outputs locally before sharing diagnostics.

| Area | Selected GET paths | Route code |
| --- | --- | --- |
| Health and model | `/api/status` | [System](../web/src/routes/system.js) |
| Work | `/api/agents`, `/api/agents/:id/result`, `/api/cron`, `/api/triggers` | [Agents](../web/src/routes/intelligence.js), [cron](../web/src/routes/cron.js), [triggers](../web/src/routes/triggers.js) |
| Stored knowledge | `/api/memory`, `/api/experience`, `/api/chronos/staleness`, `/api/graph/stats` | [Memory](../web/src/routes/memory.js) and [graph](../web/src/routes/intelligence.js) |
| Performance | `/api/calibration`, `/api/skills/effectiveness`, `/api/checkride/summary` | [Outcomes](../web/src/routes/intelligence.js) and [Checkride](../web/src/routes/checkride.js) |
| Extensions | `/api/mcp`, `/api/hooks` | [Integrations](../web/src/routes/integrations.js) |
| Hardware | `/api/gpu/status`, `/api/tinygrad/status` | [Providers](../web/src/routes/providers.js) |

## Training experiments

[Export](../web/src/training.js) creates a dataset from selected work. Check `GET /api/training/preview` before using `POST /api/training/export`. Inspect the actual records for personal content, credentials, tool output and data you lack permission to reuse. Keep independent test examples out of the training set.

The experimental [tinygrad training manager](../web/src/tinygrad-train.js) checks for a base model path, training data, a detected GPU and a tinygrad installation. Its [Python worker](../web/src/tinygrad-train-worker.py) accepts ChatML or Alpaca JSONL and uses a simplified tokenizer. Verify compatibility with your target model and tokenizer before relying on an adapter. The training routes list jobs, progress and saved adapters under `/api/training/jobs` and `/api/training/adapters`.

### Earlier engineering notes

The [original PRE 2.0 manual](https://github.com/sunkencity999/pre/blob/6834200d45b85eb659e4ca38cdebe087f25e72c2/README.md) preserves longer worked examples, including [hardware and installation notes](https://github.com/sunkencity999/pre/blob/6834200d45b85eb659e4ca38cdebe087f25e72c2/README.md#installation), [the tinygrad and LoRA walkthrough](https://github.com/sunkencity999/pre/blob/6834200d45b85eb659e4ca38cdebe087f25e72c2/README.md#egpu--tinygrad-integration) and [the architecture diagrams](https://github.com/sunkencity999/pre/blob/6834200d45b85eb659e4ca38cdebe087f25e72c2/README.md#architecture). Those examples describe an earlier configuration. Use current installer prompts, the linked source and your own measurements when making deployment decisions.
