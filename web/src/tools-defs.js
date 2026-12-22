// PRE Web GUI — Tool definitions for Ollama structured function calling
// Mirrors build_tools_json() from pre.m

const { getActiveConnections, isComfyUIInstalled } = require('./context');
const { IS_MAC, IS_WIN, IS_LINUX } = require('./platform');
const mcp = require('./mcp');
const { buildCustomToolDefs } = require('./custom-tools');
const { isToolAllowed } = require('./tool-tiers');

/**
 * Build Ollama-compatible tool definitions.
 * @param {Object} opts
 * @param {Set<string>} [opts.activeDomains] - Active domain names. If provided,
 *   only CORE + active-domain tools are included. If omitted, all tools load
 *   (backward compatible).
 */
function buildToolDefs(opts = {}) {
  const filtering = opts.activeDomains instanceof Set;
  const tools = [
    tool('bash', 'Run a shell command and return output', {
      command: { type: 'string', description: 'The shell command to execute' },
    }, ['command']),

    tool('read_file', 'Read file contents from disk. WebVTT (.vtt) transcripts from Zoom/Teams/Otter are auto-parsed into clean speaker-attributed text — no timestamp lines, no cue numbers — so you can summarize meetings without sifting through subtitle format noise.', {
      path: { type: 'string', description: 'File path to read' },
    }, ['path']),

    tool('list_dir', 'List directory contents', {
      path: { type: 'string', description: 'Directory path (default: cwd)' },
    }),

    tool('glob', 'Find files matching a glob pattern', {
      pattern: { type: 'string', description: 'Glob pattern (e.g. **/*.js)' },
      path: { type: 'string', description: 'Base directory (default: cwd)' },
    }, ['pattern']),

    tool('grep', 'Search file contents with regex', {
      pattern: { type: 'string', description: 'Regex pattern to search for' },
      path: { type: 'string', description: 'File or directory to search' },
      include: { type: 'string', description: 'File glob filter (e.g. *.py)' },
    }, ['pattern']),

    tool('file_write', 'Create or overwrite a file with content. Use this instead of bash/printf/cat for writing files.', {
      path: { type: 'string', description: 'File path to write' },
      content: { type: 'string', description: 'Full file content to write' },
    }, ['path', 'content']),

    tool('file_edit', 'Replace exact text in a file', {
      path: { type: 'string', description: 'File path to edit' },
      old_string: { type: 'string', description: 'Exact text to find (must match once)' },
      new_string: { type: 'string', description: 'Replacement text' },
    }, ['path', 'old_string', 'new_string']),

    // web_fetch: with stealth-siphon installed it reads JavaScript-built pages and pages long ones
    require('./tools/web-reader').available()
      ? tool('web_fetch', 'Fetch a URL. Web pages come back as clean Markdown of the main content; pages built with JavaScript are rendered in a headless browser automatically. Long content comes in parts (the result gives the offset to continue from). PDFs become text ("[PDF] {title}"), WebVTT transcripts become speaker-attributed text ("[VTT transcript] {url}"), images are saved locally, JSON and plain text come back as they are. No need for curl or pdftotext.', {
        url: { type: 'string', description: 'URL to fetch' },
        offset: { type: 'integer', description: 'Continue long content from this character offset (shown at the end of the previous part)' },
        full: { type: 'boolean', description: 'Whole page instead of the main article: for index, listing and search-result pages' },
        selector: { type: 'string', description: 'Only content inside elements matching this CSS selector' },
        render: { type: 'boolean', description: 'Force headless-browser rendering (when content is missing)' },
      }, ['url'])
      : tool('web_fetch', 'Fetch URL content (HTML/JSON/text/PDF/VTT). PDFs are auto-detected by Content-Type or magic bytes and converted to plain text — no need to shell out to pdftotext or install Python libs. WebVTT transcripts (Zoom/Teams/Otter) are similarly auto-parsed into speaker-attributed text. Returns "[PDF] {title}\\n\\n{text}" for PDFs and "[VTT transcript] {url}\\n\\n{text}" for transcripts. Long content comes in parts: the result says which offset to pass to read on.', {
        url: { type: 'string', description: 'URL to fetch' },
        offset: { type: 'integer', description: 'Read on in long content from this character offset (given at the end of the previous part)' },
      }, ['url']),

    tool('system_info', 'Get system information (OS, CPU, memory, disk)', {}),
    tool('process_list', 'List running processes', {
      filter: { type: 'string', description: 'Filter processes by name' },
    }),
    tool('process_kill', 'Kill a process by PID', {
      pid: { type: 'string', description: 'Process ID to kill' },
    }, ['pid']),

    tool('clipboard_read', 'Read clipboard contents', {}),
    tool('clipboard_write', 'Write text to clipboard', {
      content: { type: 'string', description: 'Text to copy to clipboard' },
    }, ['content']),

    tool('open_app', 'Open a file, URL, or application', {
      target: { type: 'string', description: 'Path, URL, or app name to open' },
    }, ['target']),

    tool('notify', 'Show a desktop notification', {
      title: { type: 'string', description: 'Notification title' },
      message: { type: 'string', description: 'Notification message' },
    }, ['title', 'message']),

    tool('memory_save', 'Save a persistent memory', {
      name: { type: 'string', description: 'Memory name/key' },
      type: { type: 'string', description: 'Type: user|feedback|project|reference' },
      description: { type: 'string', description: 'One-line description' },
      content: { type: 'string', description: 'Memory content' },
      scope: { type: 'string', description: 'Scope: project|global (default: project)' },
    }, ['name', 'type', 'description', 'content']),

    tool('memory_search', 'Search saved memories', {
      query: { type: 'string', description: 'Search query' },
    }),
    tool('memory_list', 'List all saved memories', {}),
    tool('memory_delete', 'Delete a saved memory', {
      query: { type: 'string', description: 'Memory name or search query to delete' },
    }, ['query']),

    // Task state (opt-in via PRE_TASK_STATE). Lets the model externalize its
    // plan + hard constraints so the harness re-surfaces the unfinished ones
    // every turn — the model never has to hold them across a long task.
    ...(process.env.PRE_TASK_STATE === '1' ? [tool('task_state', 'Record and track your plan + hard constraints for a multi-step task. At the START of any task with several steps or explicit requirements, call action=set with your steps and constraints. Then call action=update to tick items off as you satisfy them. The harness re-shows you the UNFINISHED items every turn, so you will not lose track of a constraint or step. Actions: set (task, steps[], constraints[]), update (steps[]/constraints[] = indices or substrings to mark done), show, clear.', {
      action: { type: 'string', description: 'set | update | show | clear' },
      task: { type: 'string', description: 'One-line goal (set)' },
      steps: { type: 'array', items: { type: 'string' }, description: 'Plan steps (set), or indices/substrings of steps to mark done (update)' },
      constraints: { type: 'array', items: { type: 'string' }, description: 'Hard constraints to satisfy (set), or indices/substrings to mark done (update)' },
    }, ['action'])] : []),

    tool('screenshot', 'Take a screenshot', {
      region: { type: 'string', description: 'Region: full|window|selection (default: full)' },
    }),
    tool('window_list', 'List open windows', {}),
    tool('window_focus', 'Focus/activate an application window', {
      app: { type: 'string', description: 'Application name to focus' },
    }, ['app']),
    tool('display_info', 'Get display/screen information', {}),
    tool('net_info', 'Get network interface information', {}),
    tool('net_connections', 'List active network connections', {
      filter: { type: 'string', description: 'Filter connections' },
    }),
    tool('service_status', 'Check service/daemon status', {
      service: { type: 'string', description: 'Service name to check' },
    }),
    tool('disk_usage', 'Show disk usage', {
      path: { type: 'string', description: 'Path to check (default: /)' },
    }),
    tool('hardware_info', 'Get hardware details (CPU, GPU, memory)', {}),
    // Platform-specific scripting
    ...(IS_MAC ? [tool('applescript', 'Run an AppleScript', {
      script: { type: 'string', description: 'AppleScript code to execute' },
    }, ['script'])] : []),

    ...(IS_WIN ? [tool('powershell_script', 'Run a PowerShell script', {
      script: { type: 'string', description: 'PowerShell code to execute' },
    }, ['script'])] : []),

    tool('document', 'Create a downloadable document file. Supports txt, xml, docx, xlsx, and pdf formats. For xlsx with structured data, pass a sheets array with {name, headers, rows}.', {
      title: { type: 'string', description: 'Document title / filename' },
      content: { type: 'string', description: 'Document content (text, markdown, XML, or pipe-delimited table for xlsx)' },
      format: { type: 'string', description: 'File format: txt, xml, docx, xlsx, or pdf' },
      sheets: { type: 'string', description: 'For xlsx: JSON array of {name, headers, rows} objects for multi-sheet workbooks' },
    }, ['title', 'content', 'format']),

    tool('artifact', 'Create an interactive HTML artifact (webpage, game, visualization, dashboard) that can be viewed in the browser', {
      title: { type: 'string', description: 'Title for the artifact' },
      content: { type: 'string', description: 'Full HTML content of the artifact' },
      type: { type: 'string', description: 'Type: html, svg, or markdown (default: html)' },
    }, ['title', 'content']),

    tool('data_view', 'Render structured/tabular data as an INTERACTIVE table the user can search and sort (better than a prose list for tickets, search results, comparisons, rosters, schedules, inventories). You supply the data; PRE builds a polished, filterable, sortable view. Prefer this whenever the answer is naturally a list/table with more than a couple of rows.', {
      title: { type: 'string', description: 'Heading for the view (e.g. "My Open Tickets")' },
      data: { type: 'string', description: 'JSON array of row objects, e.g. [{"Key":"DEMO-1","Priority":"P2"}, …]. Columns are derived from the keys. Use this OR columns+rows.' },
      columns: { type: 'array', items: { type: 'string' }, description: 'Column headers (when using rows)' },
      rows: { type: 'string', description: 'JSON array of row arrays aligned to columns, e.g. [["DEMO-1","P2"], …]' },
    }, ['title']),

    tool('pdf_export', 'Export an artifact to PDF for sharing', {
      title: { type: 'string', description: "Artifact title to export (or 'latest')" },
      path: { type: 'string', description: 'Output PDF path (optional)' },
    }, ['title']),

    tool('cron', 'Manage recurring scheduled tasks', {
      action: { type: 'string', description: 'Action: add|list|remove|enable|disable' },
      schedule: { type: 'string', description: '5-field cron schedule' },
      prompt: { type: 'string', description: 'Prompt to send when job triggers' },
      description: { type: 'string', description: 'Human-readable description' },
      id: { type: 'string', description: 'Job ID (for remove/enable/disable)' },
    }, ['action']),

    tool('spawn_agent', 'Spawn an autonomous sub-agent for research-heavy tasks. Use this when a task requires multiple searches, file reads, or web fetches that would clutter the main conversation. The agent runs independently, calls tools on its own, and returns a concise summary. Best for: deep research, codebase analysis, gathering background info.', {
      task: { type: 'string', description: 'Detailed task description — be specific about what to find and return' },
      timeout_minutes: { type: 'integer', description: 'Wall-clock cap in minutes (default 10, max 60). Bump it for deep research or PDF/document-heavy tasks; leave default for normal work.' },
    }, ['task']),

    tool('spawn_multi', 'Run multiple research sub-agents in PARALLEL, collecting results from all. Use when the user asks to compare, contrast, or investigate multiple independent topics. All agents run concurrently for faster results. Maximum 5 tasks. Progress is streamed to the user.', {
      tasks: { type: 'string', description: 'JSON array of task description strings, e.g. ["research X", "analyze Y"]' },
      timeout_minutes: { type: 'integer', description: 'Wall-clock cap per sub-agent in minutes (default 10, max 60). Applies to all tasks unless an individual task entry overrides it.' },
    }, ['tasks']),

    tool('list_agents', 'List all spawned sub-agents and their status (running, completed, failed)', {}),

    tool('background_agent', 'Launch an autonomous background agent that works independently while the user continues chatting. Unlike spawn_agent (which blocks), this returns immediately and the agent runs asynchronously. Use for long-running tasks: comprehensive research, codebase audits, multi-step analysis, report generation. The user gets a notification when it finishes. Actions: spawn (start a new agent), status (check progress by ID), list (show all agents), result (get full output), cancel (stop a running agent).', {
      action: { type: 'string', description: 'Action: spawn|status|list|result|cancel' },
      task: { type: 'string', description: 'Task description for the agent (for spawn)' },
      name: { type: 'string', description: 'Short display name for the agent (for spawn, optional)' },
      id: { type: 'string', description: 'Agent ID (for status/result/cancel)' },
      timeout_minutes: { type: 'integer', description: 'Wall-clock cap in minutes (default 10, max 60). For spawn only. Bump it for deep research or document-heavy tasks; leave default for normal work.' },
    }, ['action']),

    tool('monitor', 'Start, read, stop, or list background processes. Use this for long-running commands (servers, builds, watchers, tails) whose output you want to check periodically without blocking the conversation.', {
      action: { type: 'string', description: 'Action: start|read|stop|list' },
      command: { type: 'string', description: 'Shell command to run (for start)' },
      name: { type: 'string', description: 'Human-readable label for the monitor (for start)' },
      id: { type: 'string', description: 'Monitor ID (for read/stop)' },
      tail: { type: 'string', description: 'Number of recent output lines to return (for read, default 30)' },
    }, ['action']),

    tool('experience_search', 'Search the experience ledger for lessons learned from past tasks. Use this before attempting complex tasks to check if you have relevant prior experience.', {
      query: { type: 'string', description: 'Search query describing the task or problem' },
    }, ['query']),

    tool('experience_list', 'List all entries in the experience ledger (lessons from past tasks)', {}),

    tool('memory_health', 'Check the health of the memory system: staleness report, aging warnings, maintenance status', {}),

    tool('training_export', 'Export training data from conversation history and experience ledger for personal LoRA fine-tuning. Actions: preview (dry run showing what would be exported), export (generate JSONL file), list (show past exports). Supports formats: chatml (TRL/unsloth), alpaca (alpaca-lora), sharegpt (Axolotl), dpo (preference pairs from user corrections).', {
      action: { type: 'string', description: 'Action: preview|export|list' },
      format: { type: 'string', description: 'Export format: chatml|alpaca|sharegpt|dpo (for export)' },
      project: { type: 'string', description: 'Filter to sessions from a specific project (optional)' },
      min_tool_calls: { type: 'string', description: 'Minimum tool calls per training sample (default 2, use 0 for chat-only)' },
      include_experience: { type: 'string', description: 'Include experience ledger entries (default true)' },
    }, ['action']),

    tool('calibration', 'View the model\'s calibrated self-knowledge — confidence scores across task categories based on historical performance. Actions: report (full confidence report), reset (clear all calibration data).', {
      action: { type: 'string', description: 'Action: report|reset' },
    }, ['action']),

    tool('finetune', 'Fine-tune a Llama model with LoRA on eGPU using tinygrad. Requires GPU (eGPU or discrete NVIDIA). Actions: start (begin training job), status (check job progress), list (list all jobs), cancel (cancel running job), adapters (list saved LoRA adapters).', {
      action: { type: 'string', description: 'Action: start|status|list|cancel|adapters' },
      name: { type: 'string', description: 'Training job name (for start)' },
      base_model: { type: 'string', description: 'Path to base Llama model weights (for start)' },
      training_data: { type: 'string', description: 'Path to JSONL training export (for start)' },
      format: { type: 'string', description: 'Training data format: chatml|alpaca (default: chatml)' },
      id: { type: 'string', description: 'Job ID (for status/cancel)' },
      lora_rank: { type: 'string', description: 'LoRA rank (default: 16)' },
      lora_alpha: { type: 'string', description: 'LoRA alpha scaling (default: 32)' },
      learning_rate: { type: 'string', description: 'Learning rate (default: 2e-4)' },
      epochs: { type: 'string', description: 'Number of training epochs (default: 3)' },
      batch_size: { type: 'string', description: 'Batch size (default: 4)' },
      max_seq_len: { type: 'string', description: 'Max sequence length (default: 2048)' },
      quantization: { type: 'string', description: 'Base model quantization: int8|nf4|fp8|none (default: int8)' },
    }, ['action']),

    tool('knowledge_graph', 'Manage the knowledge graph: entities, relationships, and graph queries. Actions: query (find entities and their connections), add_entity (create entity), add_edge (connect entities), remove (delete entity or edge), stats (graph statistics), build (populate from all memories+experiences), subgraph (explore neighborhood around entity).', {
      action: { type: 'string', description: 'Action: query|add_entity|add_edge|remove|stats|build|subgraph' },
      query: { type: 'string', description: 'Search query (for query/subgraph)' },
      name: { type: 'string', description: 'Entity name (for add_entity/add_edge/remove/subgraph)' },
      type: { type: 'string', description: 'Entity type: person|project|system|tool|concept|organization|location|file|model (for add_entity)' },
      target: { type: 'string', description: 'Target entity name (for add_edge)' },
      relation: { type: 'string', description: 'Relation type: works_on|uses|depends_on|part_of|related_to|created_by|located_at|runs_on|trained_on|mentions (for add_edge)' },
      hops: { type: 'string', description: 'Max traversal depth (for subgraph, default: 2)' },
    }, ['action']),

    // File search (cross-platform: Spotlight on macOS, Windows Search on Windows)
    tool('spotlight', 'Search the entire machine for files by name, content, or metadata. Can filter by file type and folder. Dramatically faster than manual file searches.', {
      action: { type: 'string', description: 'Action: search|find_files|preview' },
      query: { type: 'string', description: 'Search query (searches file names AND content)' },
      folder: { type: 'string', description: 'Limit search to a specific folder path' },
      type: { type: 'string', description: 'File type filter: pdf|image|audio|video|email|presentation|spreadsheet|document|text|code|app' },
      path: { type: 'string', description: 'File path (for preview action — shows metadata)' },
      count: { type: 'integer', description: 'Max results (default: 20)' },
    }, ['action']),

    tool('request_tools', 'Load additional tool domains on demand. Use this when you need a tool that is not currently available. Domains: devops (process/network/disk monitoring), desktop (computer control, clipboard, notifications), pim (email, calendar, contacts, reminders, notes), code (AppleScript/PowerShell), media (image generation, voice, browser, PDF export), automation (cron, agents, workflows, RAG, triggers, custom tools), cloud (GitHub, Jira, Slack, etc.), or "all" to load everything.', {
      domain: { type: 'string', description: 'Domain to activate: devops|desktop|pim|code|media|automation|cloud|all' },
    }, ['domain']),

    tool('session_search', 'Search across all past conversations for specific text, commands, or topics. Useful for finding previous solutions, discussions, or tool outputs.', {
      query: { type: 'string', description: 'Search text or regex pattern' },
      project: { type: 'string', description: 'Limit search to a specific project (optional)' },
      count: { type: 'integer', description: 'Max results (default: 20)' },
    }, ['query']),
  ];

  // Conditional: native mail (macOS + Windows only — no stable Linux mail DBus API)
  if (IS_MAC || IS_WIN) {
    const mailDesc = IS_WIN
      ? 'Send, read, and search email using Outlook. Works with any configured email account (Exchange, Gmail, IMAP). No API keys needed — uses the native mail client.'
      : 'Send, read, and search email using the macOS Mail app. Works with any configured email account (iCloud, Gmail, Exchange, Outlook). No API keys needed — uses the native mail client.';
    tools.push(tool('apple_mail', mailDesc, {
      action: { type: 'string', description: 'Action: send|draft|search|read|list_recent|list_mailboxes|list_accounts' },
      to: { type: 'string', description: 'Recipient email address' },
      cc: { type: 'string', description: 'CC email address' },
      bcc: { type: 'string', description: 'BCC email address' },
      subject: { type: 'string', description: 'Email subject line' },
      body: { type: 'string', description: 'Email body text' },
      query: { type: 'string', description: 'Search query (subject or sender)' },
      id: { type: 'string', description: 'Message ID (from search/list results)' },
      mailbox: { type: 'string', description: 'Mailbox name (default: inbox)' },
      account: { type: 'string', description: 'Account name filter (optional)' },
      count: { type: 'integer', description: 'Max results (default: 15)' },
    }, ['action']));
  }

  // Native PIM tools: calendar, contacts, reminders, notes (all platforms)
  // macOS: EventKit/AppleScript, Windows: Outlook COM, Linux: GNOME Evolution Data Server via gdbus
  {
    const calDesc = IS_WIN
      ? 'View and create calendar events using Outlook. Works with any configured calendar (Exchange, Google, IMAP). No API keys needed.'
      : IS_LINUX
      ? 'View and create calendar events via GNOME Evolution Data Server. Works with any configured calendar (Google, CalDAV, local). No API keys needed.'
      : 'View and create calendar events using the macOS Calendar app. Works with any configured calendar (iCloud, Google, Exchange). No API keys needed.';
    tools.push(tool('apple_calendar', calDesc, {
      action: { type: 'string', description: 'Action: today|week|list_events|create_event|search|list_calendars|delete_event' },
      title: { type: 'string', description: 'Event title (for create_event)' },
      start: { type: 'string', description: 'Start date/time, e.g. "April 15, 2026 10:00:00 AM"' },
      end: { type: 'string', description: 'End date/time (defaults to 1 hour after start)' },
      location: { type: 'string', description: 'Event location' },
      notes: { type: 'string', description: 'Event notes/description' },
      calendar: { type: 'string', description: 'Calendar name (optional — defaults to first calendar)' },
      query: { type: 'string', description: 'Search query for event titles' },
      days: { type: 'integer', description: 'Number of days to show (default: 7)' },
      id: { type: 'string', description: 'Event UID (for delete_event)' },
    }, ['action']));

    const contactsDesc = IS_WIN
      ? 'Search and read contacts from Outlook. Works with any synced account (Exchange, Google, IMAP). No API keys needed.'
      : IS_LINUX
      ? 'Search and read contacts via GNOME Evolution Data Server. Works with any synced account (Google, CardDAV, local). No API keys needed.'
      : 'Search and read contacts from the macOS Contacts app. Works with any synced account (iCloud, Google, Exchange). No API keys needed.';
    tools.push(tool('apple_contacts', contactsDesc, {
      action: { type: 'string', description: 'Action: search|read|list_groups|count' },
      query: { type: 'string', description: 'Search by name or organization' },
      name: { type: 'string', description: 'Contact name to search or read' },
      id: { type: 'string', description: 'Contact ID (from search results)' },
      count: { type: 'integer', description: 'Max search results (default: 20)' },
    }, ['action']));

    const remindersDesc = IS_WIN
      ? 'Create, list, complete, and search tasks using Outlook Tasks. Works with any configured account (Exchange, IMAP). No API keys needed.'
      : IS_LINUX
      ? 'Create, list, complete, and search tasks via GNOME Evolution Data Server. Works with any configured task list (Google, CalDAV, local). No API keys needed.'
      : 'Create, list, complete, and search reminders using the macOS Reminders app. Works with any configured account (iCloud, Exchange). No API keys needed.';
    tools.push(tool('apple_reminders', remindersDesc, {
      action: { type: 'string', description: 'Action: add|list|complete|search|list_lists|delete' },
      title: { type: 'string', description: 'Reminder title (for add/complete)' },
      notes: { type: 'string', description: 'Reminder notes/description' },
      list: { type: 'string', description: 'Reminder list name (default: default list)' },
      due: { type: 'string', description: 'Due date, e.g. "April 15, 2026 10:00:00 AM"' },
      priority: { type: 'string', description: 'Priority: high|medium|low|none' },
      id: { type: 'string', description: 'Reminder ID (from search/list results)' },
      query: { type: 'string', description: 'Search query' },
      count: { type: 'integer', description: 'Max results (default: 25)' },
      completed: { type: 'boolean', description: 'Show completed reminders too (default: false)' },
    }, ['action']));

    const notesDesc = IS_WIN || IS_LINUX
      ? 'Search, read, and create notes stored as local markdown files in ~/.pre/notes/. Simple and portable.'
      : 'Search, read, and create notes using the macOS Notes app. Works with any configured account (iCloud, Google, Exchange). No API keys needed.';
    tools.push(tool('apple_notes', notesDesc, {
      action: { type: 'string', description: 'Action: search|read|create|list_recent|list_folders' },
      title: { type: 'string', description: 'Note title (for create/read)' },
      body: { type: 'string', description: 'Note body content (for create)' },
      folder: { type: 'string', description: 'Folder name (for create/list_recent)' },
      query: { type: 'string', description: 'Search query (searches titles and content)' },
      id: { type: 'string', description: 'Note ID (from search/list results)' },
      count: { type: 'integer', description: 'Max results (default: 20)' },
    }, ['action']));
  }

  // Conditional: computer use (desktop automation). Offered where there is a
  // desktop to operate — this machine's, or the user's own computer through
  // the host bridge — in the words that computer supplies (element-level
  // when it can read apps' buttons and menus, pixels otherwise). The
  // definitions live in tools/computer-spec.js, shared with the CLI.
  const desktop = require('./desktop');
  const desk = desktop.describe();
  if (desk.computer.available && desk.computer.tool) {
    const spec = desk.computer.tool;
    tools.push(tool(spec.name, spec.description, spec.properties, spec.required));
  }

  // Conditional: browser
  const browserTool = require('./tools/browser');
  if (browserTool.isAvailable()) {
    tools.push(tool('browser', 'Control a headless Chrome browser. Navigate web pages, take screenshots, click elements, type text, read content. The browser returns screenshots as base64 images after each action so you can see what happened.', {
      action: { type: 'string', description: 'Action: navigate|screenshot|click|type|press|scroll|read|evaluate|select|back|forward|wait|close' },
      url: { type: 'string', description: 'URL to navigate to (for navigate)' },
      selector: { type: 'string', description: 'CSS selector for click/type/wait' },
      text: { type: 'string', description: 'Text to type, or text content to click on' },
      x: { type: 'integer', description: 'X coordinate for click' },
      y: { type: 'integer', description: 'Y coordinate for click' },
      key: { type: 'string', description: 'Key to press (Enter, Tab, Escape, etc.)' },
      direction: { type: 'string', description: 'Scroll direction: up|down' },
      amount: { type: 'integer', description: 'Scroll amount in pixels' },
      script: { type: 'string', description: 'JavaScript to evaluate in page context' },
      clear: { type: 'boolean', description: 'Clear field before typing' },
      full_page: { type: 'boolean', description: 'Take full-page screenshot' },
    }, ['action']));
  }

  // Conditional: image_generate
  if (isComfyUIInstalled()) {
    tools.push(tool('image_generate',
      'Generate an image locally on the GPU. INSTALLED AND OPERATIONAL. Returns a file path to the generated PNG.',
      {
        prompt: { type: 'string', description: 'Detailed image description' },
        width: { type: 'integer', description: 'Width in pixels (default: 1024, max: 1536)' },
        height: { type: 'integer', description: 'Height in pixels (default: 1024, max: 1536)' },
        style: { type: 'string', description: 'Optional style prefix: photorealistic, artistic, cartoon, illustration, cinematic' },
      }, ['prompt']));
  }

  // web_search: always available (Brave API if configured, DuckDuckGo fallback otherwise)
  const conns = getActiveConnections();
  tools.push(tool('web_search', 'Search the web (returns titles, URLs, and snippets)', {
    query: { type: 'string', description: 'Search query' },
    count: { type: 'integer', description: 'Number of results (default: 5)' },
  }, ['query']));

  if (conns.github) {
    tools.push(tool('github', 'Interact with GitHub', {
      action: { type: 'string', description: 'Action: list_repos|search_repos|list_issues|read_issue|list_prs|read_pr|user' },
      repo: { type: 'string', description: 'Repository (owner/name)' },
      query: { type: 'string', description: 'Search query' },
      number: { type: 'integer', description: 'Issue/PR number' },
      username: { type: 'string', description: 'GitHub username (omit for authenticated user)' },
      state: { type: 'string', description: 'State filter: open|closed|all' },
    }, ['action']));
  }

  if (conns.google) {
    tools.push(tool('gmail', 'Gmail API operations (Google account only — on macOS prefer apple_mail which covers all accounts)', {
      action: { type: 'string', description: 'Action: search|read|send|draft|trash|labels|profile' },
      query: { type: 'string', description: 'Search query' },
      id: { type: 'string', description: 'Message/thread ID' },
      to: { type: 'string', description: 'Recipient email' },
      subject: { type: 'string', description: 'Email subject' },
      body: { type: 'string', description: 'Email body' },
      account: { type: 'string', description: 'Google account' },
    }, ['action']));

    tools.push(tool('gdrive', 'Google Drive operations', {
      action: { type: 'string', description: 'Action: list|search|download|upload|mkdir|share|delete' },
      id: { type: 'string', description: 'File/folder ID' },
      path: { type: 'string', description: 'Local file path' },
      name: { type: 'string', description: 'File name' },
      query: { type: 'string', description: 'Search query' },
      account: { type: 'string', description: 'Google account' },
    }, ['action']));

    tools.push(tool('gdocs', 'Google Docs operations', {
      action: { type: 'string', description: 'Action: create|read|append' },
      id: { type: 'string', description: 'Document ID' },
      title: { type: 'string', description: 'Document title' },
      content: { type: 'string', description: 'Content to write' },
      account: { type: 'string', description: 'Google account' },
    }, ['action']));
  }

  if (conns.jira) {
    tools.push(tool('jira', 'Interact with Jira Server. Read comments with get_comments (or get_issue, which already includes the recent comments); "comment" ADDS a new comment.', {
      action: { type: 'string', description: 'Action: search|get_issue|get_comments|create_issue|comment|transition|assign|list_projects|get_project|my_issues. get_comments reads the comment thread; comment adds one.' },
      key: { type: 'string', description: 'Issue key (e.g. PROJ-123)' },
      project: { type: 'string', description: 'Project key (e.g. PROJ)' },
      jql: { type: 'string', description: 'JQL query for search' },
      summary: { type: 'string', description: 'Issue summary' },
      description: { type: 'string', description: 'Issue description' },
      type: { type: 'string', description: 'Issue type (default: Task)' },
      priority: { type: 'string', description: 'Priority name' },
      assignee: { type: 'string', description: 'Assignee username' },
      status: { type: 'string', description: 'Target status for transition' },
      body: { type: 'string', description: 'Comment body text' },
      count: { type: 'integer', description: 'Max results (default: 20)' },
    }, ['action']));
  }

  if (conns.servicenow) {
    tools.push(tool('servicenow', 'Interact with ServiceNow ITSM. Actions: search_incidents, get_incident, create_incident, update_incident, comment_incident, resolve_incident, my_incidents, search_kb, get_kb_article, search_changes, get_change, create_change, update_change, search_problems, get_problem, search_requests, get_request, search_request_items, get_request_item, search_catalog_tasks, get_catalog_task, get_user, search_users, list_groups, search_ci, get_ci', {
      action: { type: 'string', description: 'Action to perform' },
      sys_id: { type: 'string', description: 'ServiceNow sys_id (32-char unique key)' },
      number: { type: 'string', description: 'Record number (e.g. INC0010023, CHG0001234, KB0000123)' },
      query: { type: 'string', description: 'Raw encoded query (e.g. state=1^priority<=2^ORDERBYDESCsys_updated_on)' },
      text: { type: 'string', description: 'Free-text search (matches short_description / description / name)' },
      short_description: { type: 'string', description: 'Short description for create/update' },
      description: { type: 'string', description: 'Long description for create/update' },
      state: { type: 'string', description: 'State value (numeric ID or label)' },
      priority: { type: 'string', description: 'Priority 1-5 (1 = critical)' },
      urgency: { type: 'string', description: 'Urgency 1-3' },
      impact: { type: 'string', description: 'Impact 1-3' },
      caller_id: { type: 'string', description: 'Caller (sys_user sys_id or user_name)' },
      assigned_to: { type: 'string', description: 'Assignee user_name' },
      assignment_group: { type: 'string', description: 'Assignment group name' },
      category: { type: 'string', description: 'Category' },
      subcategory: { type: 'string', description: 'Subcategory' },
      type: { type: 'string', description: 'Record type (e.g. normal/standard/emergency for change)' },
      risk: { type: 'string', description: 'Risk level for change_request' },
      planned_start_date: { type: 'string', description: 'Planned start (YYYY-MM-DD HH:MM:SS) for change' },
      planned_end_date: { type: 'string', description: 'Planned end (YYYY-MM-DD HH:MM:SS) for change' },
      justification: { type: 'string', description: 'Change justification' },
      body: { type: 'string', description: 'Comment / work-note body' },
      internal: { type: 'boolean', description: 'For comment_incident: true = work_notes (internal), false = comments (customer-visible)' },
      close_code: { type: 'string', description: 'Resolution code for resolve_incident' },
      close_notes: { type: 'string', description: 'Resolution notes for resolve_incident' },
      user_name: { type: 'string', description: 'sys_user user_name for get_user' },
      email: { type: 'string', description: 'Email for get_user lookup' },
      request: { type: 'string', description: 'Parent sc_request number (filter for search_request_items)' },
      known_error: { type: 'boolean', description: 'Filter problems to known errors only' },
      class: { type: 'string', description: 'sys_class_name for CMDB search (e.g. cmdb_ci_computer)' },
      count: { type: 'integer', description: 'Max results (default 20, max 100)' },
    }, ['action']));
  }

  if (conns.confluence) {
    tools.push(tool('confluence', 'Interact with Confluence Server wiki', {
      action: { type: 'string', description: 'Action: search|get_page|create_page|update_page|list_spaces|get_space|get_children|get_comments|add_comment' },
      id: { type: 'string', description: 'Page or content ID' },
      title: { type: 'string', description: 'Page title' },
      space: { type: 'string', description: 'Space key to scope the search (e.g. DEMO). Just pass the key — it is applied automatically; do NOT write "space=..." yourself.' },
      cql: { type: 'string', description: 'Advanced only: a full raw CQL string, used verbatim if you truly need it. Prefer query + space for normal searches.' },
      query: { type: 'string', description: 'Free-text search terms (e.g. "style guide"). Plain words — NOT CQL. Combine with space to scope. This searches page titles and body.' },
      content: { type: 'string', description: 'Page content (Confluence storage format HTML or plain text)' },
      parent_id: { type: 'string', description: 'Parent page ID for creating child pages' },
      count: { type: 'integer', description: 'Max results (default: 20)' },
    }, ['action']));
  }

  if (conns.smartsheet) {
    tools.push(tool('smartsheet', 'Interact with Smartsheet', {
      action: { type: 'string', description: 'Action: list_sheets|get_sheet|search|create_sheet|add_rows|update_rows|delete_rows|get_columns|add_column|list_workspaces|get_workspace|add_comment|me' },
      id: { type: 'string', description: 'Sheet, workspace, or row ID' },
      name: { type: 'string', description: 'Sheet name (for get_sheet lookup or create_sheet)' },
      query: { type: 'string', description: 'Search query' },
      columns: { type: 'string', description: 'Comma-separated column names, or JSON array of {title, type} objects' },
      rows: { type: 'string', description: 'Pipe-delimited rows (val1|val2\\nval3|val4), or JSON array' },
      row_ids: { type: 'string', description: 'Comma-separated row IDs for deletion' },
      title: { type: 'string', description: 'Column title (for add_column)' },
      type: { type: 'string', description: 'Column type: TEXT_NUMBER, DATE, CONTACT_LIST, PICKLIST, CHECKBOX, etc.' },
      options: { type: 'string', description: 'Comma-separated picklist options' },
      text: { type: 'string', description: 'Comment text' },
      workspace_id: { type: 'string', description: 'Workspace ID (for creating sheets in a workspace)' },
      count: { type: 'integer', description: 'Max results (default: 25)' },
    }, ['action']));
  }

  if (conns.microsoft) {
    tools.push(tool('sharepoint', 'Interact with Microsoft SharePoint. To filter a list with list_items, the $filter must use a column\'s INTERNAL name (not its display label): call get_columns first for the exact names (display spaces appear as "_x0020_", and the primary text column is usually "Title"). Actions: search, list_sites, list_drives, list_files, read_file, upload_file, list_lists, list_items, get_page, site_usage, get_recent, get_columns, create_list_item, update_list_item, create_folder, get_file_metadata, move_file, copy_file, delete_file, list_subsites', {
      action: { type: 'string', description: 'Action to perform' },
      query: { type: 'string', description: 'Search query text' },
      site_id: { type: 'string', description: 'SharePoint site — either a Graph site ID OR a SharePoint URL (e.g. "https://contoso.sharepoint.com/operations/Lists/Applications/AllItems.aspx"), which is resolved to the site automatically.' },
      site_url: { type: 'string', description: 'Alias for site_id that takes a SharePoint URL — resolved to the site automatically.' },
      drive_id: { type: 'string', description: 'Drive ID' },
      folder_path: { type: 'string', description: 'Folder path (e.g. /General/Reports)' },
      item_id: { type: 'string', description: 'File, item, or drive item ID' },
      list_id: { type: 'string', description: 'List ID. list_items and get_columns need BOTH site_id and list_id — call list_lists first (its output includes a ready-to-use list_items call), or pass the list URL as site_id.' },
      page_id: { type: 'string', description: 'Page ID' },
      fields: { type: 'string', description: 'JSON object of field values for create_list_item/update_list_item' },
      folder_name: { type: 'string', description: 'Name for new folder (create_folder)' },
      file_name: { type: 'string', description: 'Filename for upload' },
      content: { type: 'string', description: 'File content for upload' },
      dest_folder: { type: 'string', description: 'Destination folder path (upload, move, copy)' },
      dest_drive_id: { type: 'string', description: 'Destination drive ID (move/copy across drives)' },
      filename: { type: 'string', description: 'New filename (rename via move, or copy target name)' },
      filter: { type: 'string', description: 'OData filter for list_items' },
      count: { type: 'integer', description: 'Max results (default: 25)' },
    }, ['action']));
  }

  if (conns.slack) {
    tools.push(tool('slack', 'Interact with Slack', {
      action: { type: 'string', description: 'Action: list_channels|get_channel|history|send|reply|update|react|search|list_users|get_user|me' },
      channel: { type: 'string', description: 'Channel name (#general) or ID (C0123456)' },
      text: { type: 'string', description: 'Message text' },
      thread_ts: { type: 'string', description: 'Thread timestamp for replies' },
      ts: { type: 'string', description: 'Message timestamp (for update/react)' },
      emoji: { type: 'string', description: 'Emoji name for reactions (e.g. thumbsup)' },
      query: { type: 'string', description: 'Search query' },
      user: { type: 'string', description: 'User ID or @username' },
      count: { type: 'integer', description: 'Max results (default varies by action)' },
    }, ['action']));
  }

  if (conns.wolfram) {
    tools.push(tool('wolfram', 'Query Wolfram Alpha for computation/facts', {
      query: { type: 'string', description: 'Query for Wolfram Alpha' },
    }, ['query']));
  }

  if (conns.telegram) {
    tools.push(tool('telegram', 'Send messages via Telegram bot', {
      action: { type: 'string', description: 'Action: send|get_me|get_updates|get_chat' },
      chat_id: { type: 'string', description: 'Chat ID to send to (auto-detected from recent messages if omitted)' },
      text: { type: 'string', description: 'Message text to send' },
      parse_mode: { type: 'string', description: 'Parse mode: Markdown|HTML (default: Markdown)' },
    }, ['action']));
  }

  if (conns.linear) {
    tools.push(tool('linear', 'Interact with Linear project tracking. Actions: list_issues, search, get_issue, create_issue, update_issue, add_comment, list_projects, list_teams, list_cycles, list_labels, me', {
      action: { type: 'string', description: 'Action to perform' },
      query: { type: 'string', description: 'Search query' },
      id: { type: 'string', description: 'Issue ID or identifier (e.g. ENG-123)' },
      key: { type: 'string', description: 'Issue identifier (e.g. ENG-123)' },
      title: { type: 'string', description: 'Issue title (for create)' },
      description: { type: 'string', description: 'Issue description' },
      team: { type: 'string', description: 'Team key (e.g. ENG)' },
      project: { type: 'string', description: 'Project name' },
      status: { type: 'string', description: 'Status name or state ID' },
      priority: { type: 'string', description: 'Priority (0=none, 1=urgent, 2=high, 3=medium, 4=low)' },
      assignee: { type: 'string', description: 'Assignee ID' },
      body: { type: 'string', description: 'Comment body text' },
      count: { type: 'integer', description: 'Max results (default: 25)' },
    }, ['action']));
  }

  if (conns.zoom) {
    tools.push(tool('zoom', 'Interact with Zoom. Actions: list_meetings, get_meeting, create_meeting, update_meeting, delete_meeting, list_recordings, list_users, me', {
      action: { type: 'string', description: 'Action to perform' },
      id: { type: 'string', description: 'Meeting ID' },
      topic: { type: 'string', description: 'Meeting topic/title' },
      start_time: { type: 'string', description: 'Start time ISO 8601 (e.g. 2026-04-15T10:00:00Z)' },
      duration: { type: 'integer', description: 'Duration in minutes' },
      agenda: { type: 'string', description: 'Meeting agenda' },
      timezone: { type: 'string', description: 'Timezone (e.g. America/Los_Angeles)' },
      type: { type: 'string', description: 'Meeting type: scheduled|instant' },
      user_id: { type: 'string', description: 'User ID (default: me)' },
      from: { type: 'string', description: 'Start date for recordings (YYYY-MM-DD)' },
      to: { type: 'string', description: 'End date for recordings (YYYY-MM-DD)' },
      count: { type: 'integer', description: 'Max results' },
    }, ['action']));
  }

  if (conns.figma) {
    tools.push(tool('figma', 'Interact with Figma design files. Actions: get_file, get_file_nodes, get_comments, post_comment, list_projects, get_project_files, get_team_projects, get_file_versions, get_images, me', {
      action: { type: 'string', description: 'Action to perform' },
      file_key: { type: 'string', description: 'Figma file key (from URL: figma.com/file/<key>/...)' },
      ids: { type: 'string', description: 'Comma-separated node IDs' },
      team_id: { type: 'string', description: 'Team ID' },
      project_id: { type: 'string', description: 'Project ID' },
      message: { type: 'string', description: 'Comment message' },
      comment_id: { type: 'string', description: 'Comment ID (for replies)' },
      format: { type: 'string', description: 'Export format: png|jpg|svg|pdf' },
      scale: { type: 'string', description: 'Export scale (default: 2)' },
      depth: { type: 'integer', description: 'Traversal depth for get_file' },
    }, ['action']));
  }

  if (conns.asana) {
    tools.push(tool('asana', 'Interact with Asana project management. Actions: list_workspaces, list_projects, get_project, list_tasks, get_task, create_task, update_task, add_comment, search, list_sections, me', {
      action: { type: 'string', description: 'Action to perform' },
      id: { type: 'string', description: 'Task or project GID' },
      gid: { type: 'string', description: 'Asana GID (same as id)' },
      workspace: { type: 'string', description: 'Workspace GID' },
      project: { type: 'string', description: 'Project GID' },
      section: { type: 'string', description: 'Section GID' },
      team: { type: 'string', description: 'Team GID' },
      name: { type: 'string', description: 'Task name' },
      notes: { type: 'string', description: 'Task description' },
      assignee: { type: 'string', description: 'Assignee (GID or email)' },
      due_on: { type: 'string', description: 'Due date (YYYY-MM-DD)' },
      completed: { type: 'boolean', description: 'Mark task complete/incomplete' },
      query: { type: 'string', description: 'Search query' },
      text: { type: 'string', description: 'Comment text' },
      count: { type: 'integer', description: 'Max results (default: 25)' },
    }, ['action']));
  }

  if (conns.dynamics365) {
    tools.push(tool('dynamics365', 'Interact with Dynamics 365 / Dataverse. Actions: search, get_record, create_record, update_record, delete_record, list_records, get_entity_metadata, list_entities, whoami', {
      action: { type: 'string', description: 'Action to perform' },
      entity: { type: 'string', description: 'Entity set name (e.g. accounts, contacts, incidents, leads, opportunities)' },
      id: { type: 'string', description: 'Record GUID' },
      query: { type: 'string', description: 'Search text' },
      field: { type: 'string', description: 'Field name to search in (default: name)' },
      select: { type: 'string', description: 'OData $select — comma-separated fields to return' },
      filter: { type: 'string', description: 'OData $filter expression' },
      orderby: { type: 'string', description: 'OData $orderby expression' },
      expand: { type: 'string', description: 'OData $expand for related entities' },
      data: { type: 'string', description: 'JSON object of field values for create/update' },
      count: { type: 'integer', description: 'Max results (default: 20)' },
    }, ['action']));
  }

  // Workflow capture and replay
  tools.push(tool('workflow', 'Record, replay, and manage desktop automation workflows. Record a sequence of Computer Use actions, save as a replayable workflow, and replay on demand or schedule via cron. Actions: record (start capturing), stop (save recording), status, list, replay (re-execute), show (view steps), delete, export', {
    action: { type: 'string', description: 'Action: record, stop, status, list, replay, show, delete, export' },
    name: { type: 'string', description: 'Workflow name (for record, replay, show, delete, export)' },
    description: { type: 'string', description: 'Workflow description (for record)' },
    speed: { type: 'number', description: 'Replay speed multiplier (default: 1.0, 2.0 = double speed)' },
  }, ['action']));

  // Voice (speech-to-text / text-to-speech)
  if (require('./tools/voice').hasWhisper || require('./tools/voice').hasSay) {
    tools.push(tool('voice', 'Voice interface — speech-to-text via Whisper (local) and text-to-speech via macOS say. Actions: transcribe (audio → text), speak/say (text → audio), voices (list available), status (check capabilities)', {
      action: { type: 'string', description: 'Action: transcribe, speak, voices, status' },
      text: { type: 'string', description: 'Text to speak (for speak/say action)' },
      path: { type: 'string', description: 'Path to audio file (for transcribe action)' },
      audio_base64: { type: 'string', description: 'Base64-encoded audio data (for transcribe from browser)' },
      mime_type: { type: 'string', description: 'Audio MIME type (default: audio/webm)' },
      voice: { type: 'string', description: 'TTS voice name (default: Samantha)' },
      rate: { type: 'integer', description: 'TTS speaking rate in WPM (default: 185)' },
      output: { type: 'string', description: 'Output file path for TTS audio' },
      format: { type: 'string', description: 'Output format: aiff (default) or mp3' },
      model: { type: 'string', description: 'Whisper model: tiny.en, base.en, small.en, medium.en (default: base.en)' },
      language: { type: 'string', description: 'Language code for transcription (default: en)' },
    }, ['action']));
  }

  // Event-driven triggers
  tools.push(tool('trigger', 'Event-driven triggers that fire prompts in response to events (file changes, webhooks, polling). Like cron but reactive instead of scheduled. Actions: add, list, remove, enable, disable', {
    action: { type: 'string', description: 'Action: add (create trigger), list (show all), remove (delete), enable, disable' },
    type: { type: 'string', description: 'Trigger type: file_watch (fires on file changes), webhook (fires on HTTP POST), or polling (proactive service monitoring)' },
    name: { type: 'string', description: 'Human-readable name for the trigger' },
    prompt: { type: 'string', description: 'Prompt to execute when triggered. Variables: {file} {event} {path} for file_watch; {payload} {headers} for webhook; {services} for polling. For polling, leave empty to use default briefing prompt.' },
    path: { type: 'string', description: 'Directory or file to watch (for file_watch type)' },
    glob: { type: 'string', description: 'Glob pattern to filter watched files (e.g. "*.log", "*.py")' },
    recursive: { type: 'boolean', description: 'Watch subdirectories recursively (default: true)' },
    debounce: { type: 'integer', description: 'Debounce interval in ms — batches rapid changes (default: 3000)' },
    secret: { type: 'string', description: 'Secret for webhook authentication (X-Webhook-Secret header)' },
    services: { type: 'array', items: { type: 'string' }, description: 'Services to monitor for polling type: github, gmail, jira, slack, calendar, or "all" (default: all connected)' },
    interval_minutes: { type: 'integer', description: 'Polling interval in minutes (default: 60, minimum: 15)' },
    id: { type: 'string', description: 'Trigger ID (for remove/enable/disable)' },
  }, ['action']));

  // RAG (local document intelligence)
  tools.push(tool('rag', 'Local document RAG (Retrieval-Augmented Generation). Index files and directories into searchable vector databases for semantic search. Use this to find information across codebases, documents, notes, and any text files. Actions: index, search, list, status, delete', {
    action: { type: 'string', description: 'Action: index (index files/directory), search (semantic search), list (show all indexes), status (detailed index info), delete (remove an index)' },
    path: { type: 'string', description: 'File or directory path to index (for index action)' },
    query: { type: 'string', description: 'Natural language search query (for search action)' },
    index_name: { type: 'string', description: 'Index name (default: "default"). Use different names to organize separate document collections.' },
    top_k: { type: 'integer', description: 'Number of results to return (for search, default: 5, max: 20)' },
    min_score: { type: 'number', description: 'Minimum similarity threshold 0-1 (for search, default: 0.3)' },
    recursive: { type: 'boolean', description: 'Index subdirectories recursively (default: true)' },
    description: { type: 'string', description: 'Human-readable description for the index (for index action)' },
  }, ['action']));

  // Custom tool management
  tools.push(tool('custom_tool', 'Create, manage, and inspect self-defined virtual tools. These let you build reusable parameterized tools from prompt templates, workflows, or multi-step chains. Actions: create, list, show, delete, from_workflow', {
    action: { type: 'string', description: 'Action: create (build a new tool), list (show all), show (inspect one), delete (remove), from_workflow (convert a workflow)' },
    name: { type: 'string', description: 'Tool name (alphanumeric + underscores). Will be callable as "custom_<name>"' },
    description: { type: 'string', description: 'What the tool does (shown in tool list)' },
    parameters: { type: 'string', description: 'JSON array of parameter definitions: [{"name":"x","type":"string","description":"...","required":true}]' },
    template: { type: 'string', description: 'For prompt-type tools: the prompt template. Use ${param_name} for parameter substitution' },
    workflow_name: { type: 'string', description: 'For workflow-type tools: name of an existing workflow to replay' },
    steps: { type: 'string', description: 'For chain-type tools: JSON array of [{tool:"tool_name", args:{...}}]. Use ${param} for substitution, ${step1} for previous results' },
    speed: { type: 'number', description: 'Workflow replay speed multiplier (default: 1.0)' },
  }, ['action']));

  // Append dynamic custom tools (user-created virtual tools)
  try {
    const customTools = buildCustomToolDefs();
    tools.push(...customTools);
  } catch {}

  // PRE Buddy robot control. Always defined; the handler reports back when no
  // robot is connected, so a spurious call is harmless and self-explaining.
  tools.push(tool('buddy_control',
    'Adjust the connected PRE Buddy robot (the physical desk avatar) — LED ring, volume, animations, character. Only takes effect when a robot is connected via the pre-buddy bridge. Pass only the fields you want to change.', {
      led_color: { type: 'string', description: 'LED ring color: off|blue|green|amber|red|white|cyan|purple|yellow, or "auto" to follow the character default' },
      led_brightness: { type: 'number', description: 'LED brightness, 0-255' },
      volume: { type: 'number', description: 'Speaker volume, 0-100' },
      idle_anim: { type: 'boolean', description: 'Enable the gentle idle head-sway' },
      thinking_anim: { type: 'boolean', description: 'Enable the "thinking" face + sway shown while awaiting a reply' },
      boot_chime: { type: 'boolean', description: 'Play the two-note chime at startup' },
      character: { type: 'string', description: 'Personality: sage|sprout|sentinel' },
    }));

  // Append MCP tools from all connected servers
  const mcpTools = mcp.getAllTools();
  tools.push(...mcpTools);

  // Desktop tools (screenshot, windows, clipboard, open_app, notify) only
  // where there is a desktop: a PRE in a container without the host bridge
  // has none, and offering them only invites calls that cannot work.
  const offered = tools.filter(t => t.function.name === 'computer' || desk.tools.includes(t.function.name) || !desktop.TOOLS.includes(t.function.name));

  // Progressive disclosure: filter to CORE + active domains when requested
  if (filtering) {
    return offered.filter(t => isToolAllowed(t.function.name, opts.activeDomains));
  }
  return offered;
}

function tool(name, description, properties, required = []) {
  return {
    type: 'function',
    function: {
      name,
      description,
      parameters: {
        type: 'object',
        properties,
        required,
        additionalProperties: false,
      },
    },
  };
}

module.exports = { buildToolDefs };
