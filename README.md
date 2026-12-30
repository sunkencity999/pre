# PRE · Personal Reasoning Engine

**Change the model. Keep the work.**

PRE is a local-first AI agent for macOS, Windows and Linux. Give it a task in a browser or terminal. It can search your files, operate software, pause for a decision and deliver a report, a patch or an interactive table. Your machine keeps the conversation, the procedures you develop together and a record of how they worked.

[Install PRE](#install-pre) · [Try the interactive demo](https://sunkencity999.github.io/pre/) · [Explore the tools](docs/TOOLS.md) · [Build with PRE](#for-builders)

[![PRE’s web interface showing the field kit table card with Open and Download controls, followed by a recommendation to charge the lamp and camera.](docs/images/pre-field-kit.png)](docs/images/pre-field-kit.png)

*The running web app with sample data and scripted model replies. PRE executed the tool and built the table shown below. The [browser demo](https://sunkencity999.github.io/pre/) simulates a longer task you can interrupt and steer.*

## Why build a personal reasoning engine?

Suppose you change models on Friday. On Monday, should you have to teach your assistant how you work all over again?

A model can reason about the material in front of it. **PRE’s job is to bring the right material back, give the model a way to act and let you judge the result.** A correction you made last week, a useful sequence of steps and the file those steps produced are three different things. Each deserves a life beyond the prompt that created it.

That’s what *personal* means here. You choose where inference runs. You can inspect the memories, reuse a procedure and try a replacement model on examples from your own work. Switching providers within the same PRE installation leaves that local history in place. How well the new model uses it is something you can test.

A second goal is to make capable agents practical on hardware people already own. A laptop can do the work locally or use a larger model on a home server. Either way, PRE can keep the tools close to the files and apps they operate. You decide which context you’re willing to send to the model.

PRE runs on its own. It also powers the desktop editions of [Holon](https://github.com/sunkencity999/holon), an AI-first cyberdeck. PRE runs the agent loop and manages tools and memory. Holon gives that engine a presence on the machine, with a voice, a live view of the work and controls for taking over. Holon on Android has its own native engine.

## One task, three ways to learn

Try this in the web app with a model that supports tool calls. It needs no connected accounts.

> Use `data_view` to make a sortable field kit checklist. Show battery level and flag anything under 40% for charging. Recorder 72%, camera 35%, radio 88%, lamp 24%, tablet 63%.

PRE adds a table card to the conversation as soon as `data_view` finishes. Select **Open**, click **Device** to sort by name and type **Charge** in the filter. You should see two rows.

[![The filtered checklist shows Camera at 35% and Lamp at 24%, both marked Charge.](docs/images/pre-checklist.png)](docs/images/pre-checklist.png)

Now change one rule in the same conversation.

> The radio is our emergency backup. Flag it below 90%. Keep the 40% threshold for everything else. Rebuild the checklist.

The new table should flag the radio, camera and lamp. What should PRE carry forward to the next trip?

| What you want to keep | How PRE handles it |
| --- | --- |
| **A decision** | Ask PRE to remember the radio rule for field trips. Inspect it in **Memory** and correct it if the scope is wrong. Next time, supply fresh readings. |
| **A way of working** | For a longer routine, record a [workflow](web/README.md#workflow-capture-and-replay) you can replay. PRE can also [turn a successful sequence of tool calls into a reusable skill](web/src/skills.js) and track how often it needs correction. |
| **A way to judge the model** | [Checkride](#how-checkride-works) draws test cases from eligible past work. When you change models, you can compare how they handle familiar decisions before trusting them with a live task. |

The rule is worth remembering. The battery readings will be out of date by tomorrow. PRE can [flag older memories for review](web/src/chronos.js), but only you know when the rule itself changes.

## Install PRE

**Already using Holon Desktop?** Its [installer](https://github.com/sunkencity999/holon#install-holon-and-pre) brings in a tested revision of PRE. Use Holon’s updater for that installation. The steps below are for a standalone engine.

### Choose where to run the model

| Choose | When to use it |
| --- | --- |
| **Ollama** | You want the default local Gemma setup. The installer downloads the weights. |
| **llama.cpp** | You want PRE to manage a local `llama-server` process. |
| **LM Studio** | You already have a model loaded. Start its local server first. |
| **API endpoint** | You run inference on another machine or use a hosted service. Supply the URL, model and any credentials for an OpenAI-compatible, Azure or Anthropic endpoint. |

**Before downloading Gemma**, allow roughly 15–28 GB for model weights, depending on quantization. The installers check for at least 32 GB of memory on Apple Silicon or 16 GB on Windows, Linux and Intel Macs. Intel Macs also need a supported external GPU for this option. If your machine falls short, choose an existing model in LM Studio or an endpoint on another machine.

Choose a tool-capable model for agent work. Image input also depends on the model and provider. For unattended installs and provider flags, see [where the model runs](web/README.md#where-the-model-runs).

### Install and launch

With Git installed, open a terminal and run these commands.

```sh
git clone https://github.com/sunkencity999/pre.git
cd pre
```

Run the installer for your system from that folder. Review its prompts for software downloads, optional integrations and startup at login.

- **macOS** — Run [`./install.sh`](install.sh), then double-click [Launch PRE.command](Launch%20PRE.command). Use macOS 14 or later on Apple Silicon, or 12.1 or later on Intel.
- **Windows 10 or later** — Double-click [install.cmd](install.cmd), then [Launch PRE.cmd](Launch%20PRE.cmd).
- **Linux** — Run [`./install-linux.sh`](install-linux.sh), then [`./web/pre-server.sh --open`](web/pre-server.sh). The installer recognizes apt, dnf and pacman.

The default address is [127.0.0.1:7749](http://127.0.0.1:7749). Try the [field kit example](#one-task-three-ways-to-learn) before adding an account or enabling desktop access. If you get a written description without a tool call, check that your model and server support tool calling.

**Prefer a terminal?** Run `node web/pre-cli.js` from the repository root after installation. This cross-platform client uses the same server and tools as the browser. The [native macOS CLI](engine/pre.m) is a separate implementation with its own commands.

## How PRE works

The model proposes the next action. PRE supplies the context, checks the request, runs the tool and feeds the result back. The loop matters most when the first attempt fails. A missing file, a changed window or your correction can change the next step.

### During a task

1. **Select context.** PRE brings relevant memories and recent messages into the conversation. It [checks the model’s context window](web/src/context-window.js) and can [summarize older turns](web/src/compression.js) to make room. Keep exact figures and source material in files you can reopen.
2. **Choose tools.** The [generated catalog](docs/TOOLS.md) contains **82 built-in tool definitions** across supported configurations. Operating system, permissions, dependencies and connected services determine what’s available. [Tool selection](web/src/tool-tiers.js) can narrow the list and let the model request more as it works.
3. **Act and observe.** The [agent loop](web/src/tools.js) runs a tool and returns the result to the model. It can group independent reads and run actions that change things in sequence. The model can inspect the result and adjust its next step.
4. **Steer.** Send a correction while PRE is working or stop the turn. With [task state](web/src/task-state.js) enabled, you can edit the plan and its constraints in **Plan**. PRE brings them back on subsequent turns. Stopping a turn cannot undo a change already made.

### Beyond the conversation

| Ask PRE to… | What makes it possible |
| --- | --- |
| Compare a folder of reports and show where a figure came from | [Local document indexes](web/README.md#local-rag-document-intelligence), file tools and searchable tables |
| Research a question and deliver a report with sources | [Deep Research](web/README.md#15-deep-research-mode) gathers pages, takes notes and assembles a report you can check against the sources |
| Read a page, then work through an app with no dedicated integration | [Web reading](web/README.md#reading-the-web-web_fetch), browser tools and [desktop control](web/README.md#computer-use-desktop-automation) where supported |
| Prepare a briefing when a file arrives or on a schedule | [Event triggers](web/README.md#event-driven-triggers), scheduled jobs and [background agents](web/src/background-agents.js) while the server is running |
| Work with mail, calendars, issue trackers or team documents | [Native apps](web/README.md#native-app-integrations) and [connected services](web/README.md#cloud-integrations) using access you grant |
| Turn a spoken request into a task and read the answer aloud | [Voice input and output](web/README.md#voice-interface) with a configured transcription engine and system speech |
| Use another model for a particular kind of work | [Model routing](web/src/router.js) with additional configured models and optional delegation |

### How Checkride works

A useful question when choosing a model is **“Would it make the same mistake I corrected yesterday?”**

[Checkride](web/src/checkride.js) takes examples from past sessions, presents the situation to the model and [scores its proposed next action](web/src/checkride-score.js). The tools in the example never execute during replay. A test about sending mail can exercise the choice without sending another message.

You can flag a mistake as a *squawk* and review results by model and type of work. You can opt in to extra approval prompts for work where the model has a weak rating or too few examples. Ratings measure choices on the sampled cases. They cannot tell you that a live account still works or that a final report is accurate.

Checkride is optional. Review its history sources and model destination before enabling it. Replaying cases sends their contents to the model and consumes inference time. [Training data export](web/src/training.js) and [experimental adapter training](web/src/tinygrad-train.js) are separate operations. Remembering a preference leaves model weights unchanged.

## What you control

**Where information goes.** PRE stores its working data under `~/.pre` in a standalone installation. With a local model you can work on local files without a hosted inference account. The model receives the context PRE selects, which can include file contents, retrieved memories, tool results and screenshots. A model at home, a hosted provider and a local gateway forwarding to a paid service are different arrangements. Check the destination for each model, including any fallback or delegation you enable. Web requests, connected accounts and external tools also communicate with their own services.

**What the agent can do.** PRE runs with the access of the account that launches it. That can include shell commands and file changes. Connect only the apps you need. Treat a workflow, third-party tool or hook that can execute commands like any other program you install.

| Entry point | When a tool requests confirmation |
| --- | --- |
| Interactive web or terminal chat | You can review and approve or decline. Some tools run without a prompt. |
| [Scheduled jobs](web/src/cron-runner.js) and [background agents](web/src/background-agents.js) | PRE declines that request. Other steps can still run unattended. |
| [MCP `pre_agent`](web/src/routes/mcp-api.js) | **PRE approves automatically.** Give this route only to trusted clients. For a model reply without tool execution, use `pre_chat`. |

**Who can reach PRE.** Standalone PRE listens on loopback by default. [Bearer authentication](web/src/auth.js) is opt-in with `PRE_REQUIRE_AUTH=1`. Keep the server private. Anyone with access to the agent API may be able to read personal data or run commands. Review [MCP setup](web/README.md#mcp-server) before connecting another assistant.

### Back up and update

Finish active work and back up `~/.pre` privately, along with work files saved elsewhere. On Windows the folder is `%USERPROFILE%\.pre`. It can contain session transcripts, memories, custom tools, connection secrets and access tokens. Keep it out of source control and public bug reports.

For a standalone install, run [`./update.sh`](update.sh) on macOS or Linux, or double-click [Update PRE.cmd](Update%20PRE.cmd) on Windows. Relaunch and check the active model, a familiar session and **Memory** before resuming scheduled work.

## For builders

[![CI](https://github.com/sunkencity999/pre/actions/workflows/ci.yml/badge.svg)](https://github.com/sunkencity999/pre/actions/workflows/ci.yml)

The [Node.js server](web/server.js) connects the [browser interface](web/public), [terminal client](web/src/terminal-client.js) and [MCP server](web/src/mcp-server.js) to the agent. A container can use the [host bridge](web/README.md#from-a-container-the-host-bridge) for desktop actions. The shell and file tools still operate in the container.

- **Follow a model request.** [Inference settings](web/src/inference.js) separate provider protocol, location and billing. The [transport](web/src/ollama.js) handles streaming, sampling and reasoning controls where the server supports them. An OpenAI-compatible URL alone tells you little about the model behind it.
- **Follow a correction.** Trace [experience](web/src/experience.js), [memory](web/src/memory.js), [skills](web/src/skills.js) and [Checkride cases](web/src/checkride-cases.js). Each answers a different question about the same work.
- **Extend the engine.** Start with the [tool inventory](docs/TOOLS.md), [web app guide](web/README.md) and [operator reference](docs/REFERENCE.md). The reference covers the native CLI, task settings, background jobs, integrations and training experiments.

### Verify a change

From the repository root, use Node.js 20.19+ or 22.13+ to follow the [CI workflow](.github/workflows/ci.yml).

```sh
cd web
npm ci
npm test -- --ci
npm run gen:docs
```

Tool definitions generate [the catalog](docs/TOOLS.md) and [machine-readable counts](docs/tool-count.json). If you change the definitions, include the regenerated files. For a behavior change, include a small example of the original problem and a test for the result. Use invented data for examples and bug reports.

## Project and license

Created and maintained by [Christopher Bradford](https://github.com/sunkencity999). PRE grew out of work with Gemma, Ollama and Apple Silicon. Its goal across platforms is simple. **The time you spend teaching your computer should outlast the model you use today.**

PRE’s code is available under the [MIT License](LICENSE). Model weights and third-party services have their own terms.
