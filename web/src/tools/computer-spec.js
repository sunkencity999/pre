// PRE — the `computer` tool as the model sees it
//
// One description of the tool, for every front end: its definition (name,
// purpose, parameters) and the guidance that goes into the system prompt.
// Used by the web GUI (tools-defs.js, context.js), by the terminal bridge
// (computer-bridge.js), which hands both to the CLI engine, and by the host
// bridge (host-bridge-agent.js), which hands both to a PRE server running
// somewhere else — so the model is told the same thing wherever it runs, in
// the words that fit the computer it will operate (`os`: macos|windows|linux).

const { IS_MAC, IS_WIN } = require('../platform');

// Coordinate-based parameters: the fallback when an app exposes nothing readable.
const PIXEL_PARAMS = {
  x: { type: 'integer', description: 'X coordinate in the last screenshot (click/move/scroll without element)' },
  y: { type: 'integer', description: 'Y coordinate in the last screenshot' },
  key: { type: 'string', description: 'Key to press (return, tab, escape, space, cmd+c, ctrl+a, etc.)' },
  direction: { type: 'string', description: 'Scroll direction: up|down' },
  amount: { type: 'integer', description: 'Scroll amount (default: 3)' },
  from_x: { type: 'integer', description: 'Drag start X' },
  from_y: { type: 'integer', description: 'Drag start Y' },
  to_x: { type: 'integer', description: 'Drag end X' },
  to_y: { type: 'integer', description: 'Drag end Y' },
};

/** This machine, in the three names the wording below switches on. */
const THIS_OS = IS_MAC ? 'macos' : IS_WIN ? 'windows' : 'linux';

/** The pixel-only `computer` tool, for a machine with no accessibility helper. */
function pixelToolDefinition() {
  return {
    name: 'computer',
    description: 'Control the desktop — click, type, scroll, and take screenshots of any application. Returns a screenshot after each action so you can see the result. Use this for automating desktop applications, filling forms, navigating GUIs, and any task that requires interacting with non-browser applications.',
    properties: {
      action: { type: 'string', description: 'Action: screenshot|click|double_click|right_click|type|key|scroll|move|drag|screen_size|cursor_position' },
      text: { type: 'string', description: 'Text to type' },
      ...PIXEL_PARAMS,
    },
    required: ['action'],
  };
}

/** The `computer` tool for a machine: element-level when it can be, pixels otherwise. */
function definitionFor({ elementControl = true } = {}) {
  return elementControl ? toolDefinition() : pixelToolDefinition();
}

/** Definition of the element-level `computer` tool: { name, description, properties, required }. */
function toolDefinition() {
  return {
    name: 'computer',
    description: 'Operate desktop applications for the user. Reads the app\'s real interface elements (buttons, fields, menus) so you act on them by name instead of guessing pixels. Start with open or see to get a numbered element list, then click / type / menu / select / set on an element. Every action replies with what changed, so you rarely need a screenshot. Use run to do several steps in one call. Use screenshot with x,y only for content that is not listed as elements (canvas, images, games).',
    properties: {
    action: { type: 'string', description: 'see (list elements) | open (launch or switch to app) | apps | click | double_click | right_click | type | menu | select | set | read | wait | run | screenshot | key | scroll | move | drag | screen_size | cursor_position' },
    app: { type: 'string', description: 'App name for open/see, e.g. "TextEdit". On other actions it switches to that app first.' },
    element: { type: 'string', description: 'Which element: its number from see in brackets, "[12]", or its label, "Save" (or "button:Save" to be exact). Safest is both, as listed: "[12] Save" — the step is refused if the number and label disagree' },
    text: { type: 'string', description: 'Text to type. With element it goes into that field; without, to wherever the keyboard focus is.' },
    submit: { type: 'boolean', description: 'type: press Enter after typing' },
    clear: { type: 'boolean', description: 'type: replace what the field holds (default true); false appends' },
    path: { type: 'string', description: 'menu: the menu path, e.g. "File > Save As…". Omit to list the menus; give one name to list its items.' },
    option: { type: 'string', description: 'select: the option to choose in a pop-up, list or tab group' },
    value: { type: 'string', description: 'set: true/false for a checkbox or switch, a number for a slider, text for a field' },
    steps: { type: 'array', items: { type: 'object' }, description: 'run: actions to do in order, e.g. [{"action":"menu","path":"File > New"},{"action":"type","element":"Title","text":"Notes"},{"action":"click","element":"Save"}]. Stops at the first failure.' },
    filter: { type: 'string', description: 'see: list only elements whose kind or label matches, e.g. "button" or "save"' },
    seconds: { type: 'number', description: 'wait: seconds to wait (max 30). With text, how long to wait for that label to appear.' },
    screenshot: { type: 'boolean', description: 'Also attach a screenshot of the window to the result' },
      ...PIXEL_PARAMS,
    },
    required: ['action'],
  };
}

/** How to use the element-level tool — a block for the system prompt. */
function promptBlock(os = THIS_OS) {
  const mac = os === 'macos';
  const win = os === 'windows';
  const appNameHint = mac
    ? 'Use the app\'s short name (e.g. "News" not "Apple News", "Music" not "Apple Music", "Activity Monitor", "System Settings"). If open fails, try without the "Apple" prefix.'
    : win
      ? 'Use the app\'s name or executable name (e.g. "Notepad", "Calculator", "Edge"). If open fails, try without "Microsoft" prefix (e.g. "Edge" not "Microsoft Edge").'
      : 'Use the app\'s name or binary name (e.g. "Firefox", "Files", "Terminal"). If open fails, try the lowercase binary name.';
  const saveShortcut = mac ? 'cmd+s' : 'ctrl+s';
  return `\nCOMPUTER USE (Desktop Automation):\n`
    + `The \`computer\` tool operates desktop apps for the user. It reads each app's real interface — buttons, fields, menus — so you act on named elements instead of guessing pixel positions.\n`
    + `- START with action=open app="Name" (launches or switches to the app) or action=see. Both return a numbered list of the window's elements, e.g. [12] button "Save". ${appNameHint}\n`
    + `- ACT on an element by its number in brackets ("[12]"), by its label ("Save"), or — safest, especially in a batch — by both as listed ("[12] Save"; refused if they disagree): click · type (element + text; submit=true presses Enter) · set (checkbox, switch, slider) · select (element + option, for pop-ups, lists, tabs) · menu (path="File > Save As…").\n`
    + `- Every action replies with what changed in the window. Read that reply instead of taking a screenshot. When a dialog or a new view appears, its elements are listed — carry on from there.\n`
    + `- MENUS are the most dependable route to a command: action=menu with no path lists the menus; path="File" lists that menu's items.\n`
    + `- BATCH: when you already know the next few steps, send them together: action=run steps=[{"action":"menu","path":"File > New"},{"action":"type","element":"Title","text":"Notes"}]. It stops at the first failure and says where.\n`
    + `- read returns the window's text, or one element's full text. wait pauses until a label shows up: action=wait text="Export complete".\n`
    + `- Keyboard: action=key key="${saveShortcut}" works at any time; type without an element types wherever the keyboard focus is.\n`
    + `- If see lists few or no elements (canvas, games, some custom-drawn apps), use action=screenshot and click or type by x,y coordinates from that image. Coordinates only apply to the most recent screenshot.\n`
    + `- Do NOT use ${win ? 'powershell_script' : mac ? 'applescript' : 'shell scripts'} to inspect or click GUI elements — the computer tool does that reliably.\n`
    + `- Some steps ask the user to approve first (delete, send, pay, password fields, password managers). If the user declines, do not retry — say what you were about to do and ask how to proceed.\n`
    + `- If an element is "no longer on screen", call see again; never guess numbers. Do not repeat a failing action more than twice — change approach or report what you found.\n`
    + `- When the task is done, stop and tell the user what you did and what the result was.\n`;
}

/** How to use the pixel-only tool (screenshot, then act by coordinates). */
function pixelPromptBlock(os = THIS_OS) {
  const mac = os === 'macos';
  const win = os === 'windows';
  const modKey = mac ? 'Cmd' : 'Ctrl';
  const appSearchShortcut = mac ? 'Spotlight (Cmd+Space)' : win ? 'Start Menu (Win key)' : 'app launcher';
  const appNameHint = mac
    ? 'Use the app\'s short name (e.g. "News" not "Apple News", "Music" not "Apple Music", "Activity Monitor", "System Settings"). If open_app fails, try without the "Apple" prefix.'
    : win
      ? 'Use the app\'s name or executable name (e.g. "Notepad", "Calculator", "Edge"). If open_app fails, try without "Microsoft" prefix (e.g. "Edge" not "Microsoft Edge").'
      : 'Use the app\'s name or binary name (e.g. "Firefox", "Files", "Terminal"). If open_app fails, try the lowercase binary name.';
  const scriptNote = mac
    ? `- Do NOT use applescript to inspect or enumerate GUI elements. AppleScript UI introspection is fragile and fails on most modern apps. Use the computer tool to SEE the screen instead.\n`
      + `- AppleScript is fine for non-visual tasks (open an app, activate a window), but NOT for reading GUI content.\n`
    : win
      ? `- PowerShell can be used for non-visual tasks, but do NOT use UI Automation to inspect GUI elements — use the computer tool to SEE the screen instead.\n`
      : '';
  const saveShortcut = mac ? 'Cmd+S' : 'Ctrl+S';
  return `\nCOMPUTER USE (Desktop Automation):\n`
    + `You have a \`computer\` tool that takes screenshots and controls the mouse/keyboard.\n`
    + `- OPENING APPS: Always use \`open_app\` first — it's the most reliable way to launch applications. ${appNameHint} Only fall back to ${appSearchShortcut} if open_app fails.\n`
    + `- For ANY task involving a desktop GUI app, use the computer tool's vision loop: screenshot → see screen → click/type/key → screenshot → repeat.\n`
    + scriptNote
    + `- After opening an app, IMMEDIATELY take a screenshot to see what's on screen, then act on what you see.\n`
    + `- SEARCH FIRST: When looking for specific content in an app, ALWAYS use the search bar or ${modKey}+F FIRST:\n`
    + `  1. Look at the screenshot for a search bar, search icon (magnifying glass), or filter field\n`
    + `  2. If you see one, CLICK on it, then TYPE your search query, then press Return\n`
    + `  3. If no visible search bar, try ${modKey}+F (universal find shortcut) before scrolling manually\n`
    + `  4. Only browse/scroll manually if search is not available\n`
    + `- BEFORE TYPING: Always CLICK on the target text field or search bar first. Never assume a field has focus. Look at the screenshot, find the input field, click it, THEN type.\n`
    + `- MULTI-LINE TEXT: Use \\n in your type text for line breaks. Example: "Line one\\nLine two\\nLine three" — each \\n becomes a Return key press.\n`
    + `- DIALOGS & SAVE: When a dialog/popup appears (Save, Open, Confirm):\n`
    + `  • Press Return/Enter to activate the default (highlighted) button — this is fastest and most reliable\n`
    + `  • Press Escape to cancel\n`
    + `  • For Save dialogs: use ${saveShortcut}, then type the filename in the "Save As" field, then press Return to save\n`
    + `  • Do NOT try to click small dialog buttons — just use Return/Escape keyboard shortcuts\n`
    + `- Always take a screenshot after important actions (clicking, typing, pressing keys) to verify the result before proceeding.\n`
    + `- Keep your computer use sessions focused: screenshot → act → verify. Don't over-plan — react to what you see.\n`
    + `- AVOID LOOPS: If an action does NOT produce the expected result after 2 attempts, STOP and try a COMPLETELY different approach:\n`
    + `  • If pressing a key doesn't work, try clicking the target instead (or vice versa)\n`
    + `  • If ${appSearchShortcut} isn't responding, use open_app or window_focus\n`
    + `  • Take a fresh screenshot to see what actually happened\n`
    + `  • If truly stuck after 3 different approaches, STOP and report what you see to the user — do NOT keep trying variations of the same thing\n`
    + `- NEVER repeat the same action (click/key/type) more than twice. This is a hard rule.\n`
    + `- You have a LIMITED number of turns (~25). Be efficient — don't waste turns repeating failed actions.\n`
    + `- Once you have the information the user asked for, STOP taking actions and report your findings immediately.\n`;
}

/** The system-prompt block for a machine: element-level when it can be, pixels otherwise. */
function promptFor({ os = THIS_OS, elementControl = true } = {}) {
  return elementControl ? promptBlock(os) : pixelPromptBlock(os);
}

module.exports = { toolDefinition, pixelToolDefinition, definitionFor, promptBlock, pixelPromptBlock, promptFor, PIXEL_PARAMS, THIS_OS };
