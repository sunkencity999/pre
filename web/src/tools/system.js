// PRE Web GUI — System tools (cross-platform)
// system_info, process_list, process_kill, hardware_info, disk_usage, etc.
// Platform-specific calls are routed through ../platform.js

const { execSync } = require('child_process');
const os = require('os');
const platform = require('../platform');

function run(cmd, timeout = 10000) {
  try {
    return execSync(cmd, { encoding: 'utf-8', timeout, maxBuffer: 64 * 1024 }).trim();
  } catch {
    return '';
  }
}

function systemInfo() {
  const parts = [];
  const cpu = platform.getCpuInfo();
  if (cpu.name) parts.push(`CPU: ${cpu.name}`);

  const mem = platform.getMemoryInfo();
  parts.push(`Memory: ${mem.totalGB} GB (${mem.usagePct}% used)`);

  const disk = platform.getDiskUsage();
  parts.push(`Disk: ${disk}% used`);

  const battery = platform.getBatteryInfo();
  if (battery.percent !== null) {
    parts.push(`Battery: ${battery.percent}% (${battery.state})`);
  }

  parts.push(`OS: ${os.type()} ${os.release()} (${os.arch()})`);
  parts.push(`Hostname: ${os.hostname()}`);
  parts.push(`Uptime: ${(os.uptime() / 3600).toFixed(1)} hours`);

  return parts.join('\n');
}

function processList(args) {
  return platform.processList(args?.filter);
}

function processKill(args) {
  const pid = args?.pid;
  if (!pid) return 'Error: no pid provided';
  if (!/^\d+$/.test(pid)) return `Error: invalid pid '${pid}'`;

  try {
    process.kill(parseInt(pid), platform.IS_WIN ? undefined : 'SIGTERM');
    return `Sent termination signal to pid ${pid}`;
  } catch (err) {
    return `Error: could not end pid ${pid}: ${err.message}`;
  }
}

function hardwareInfo() {
  const parts = [];
  const cpu = platform.getCpuInfo();
  if (cpu.name) parts.push(`CPU: ${cpu.name}`);
  if (cpu.cores) parts.push(`Cores: ${cpu.cores}`);

  const mem = platform.getMemoryInfo();
  parts.push(`Memory: ${mem.totalGB} GB`);

  const gpu = platform.getGpuInfo();
  if (gpu) parts.push(gpu.startsWith('GPU:') ? gpu : `GPU:\n  ${gpu.replace(/\n/g, '\n  ')}`);

  return parts.join('\n') || 'Unable to gather hardware info';
}

function diskUsage(args) {
  return platform.diskUsageFormatted(args?.path);
}

function netInfo() {
  return platform.netInfo();
}

function netConnections(args) {
  return platform.netConnections(args?.filter);
}

function serviceStatus(args) {
  return platform.serviceStatus(args?.service);
}

function displayInfo() {
  if (platform.IS_WIN) {
    return run('powershell.exe -NoProfile -Command "Get-CimInstance Win32_VideoController | Format-List Name, AdapterRAM, DriverVersion, VideoModeDescription | Out-String"')
      || 'Error: could not read display information (PowerShell returned nothing)';
  }
  if (platform.IS_LINUX) return linuxDisplayInfo();
  return run("system_profiler SPDisplaysDataType 2>/dev/null") || 'Error: could not read display information (system_profiler returned nothing)';
}

/** Linux: the session's screens (xrandr, xdpyinfo), else the connectors the kernel reports. */
function linuxDisplayInfo() {
  const session = platform.desktopSession();
  const parts = [];
  if (session.ok) {
    const xrandr = run("xrandr --query 2>/dev/null | grep -E ' connected|^Screen|\\*'");
    if (xrandr) parts.push(xrandr);
    else {
      const dims = run("xdpyinfo 2>/dev/null | grep -E 'dimensions|resolution'");
      if (dims) parts.push(dims.replace(/^\s+/gm, ''));
    }
    parts.unshift(`Session: ${session.wayland ? 'Wayland' : 'X11'} (${session.wayland ? process.env.WAYLAND_DISPLAY : process.env.DISPLAY})`);
  }
  // What is plugged in, whether or not a session is using it.
  const connectors = run("for d in /sys/class/drm/*/status; do [ -r \"$d\" ] || continue; s=$(cat \"$d\"); [ \"$s\" = connected ] || continue; n=$(basename \"$(dirname \"$d\")\"); m=$(head -1 \"$(dirname \"$d\")/modes\" 2>/dev/null); echo \"$n: connected${m:+ ($m)}\"; done 2>/dev/null");
  if (connectors) parts.push(`Connectors:\n${connectors}`);
  if (!session.ok) {
    return `Error: no display to describe: ${session.reason}${connectors ? `\n${connectors}` : ''}`;
  }
  if (parts.length === 1) parts.push('(install x11-xserver-utils for xrandr to see resolutions)');
  return parts.join('\n');
}

/** Linux: why the clipboard cannot be used, or '' when it can. */
function clipboardProblem() {
  if (!platform.IS_LINUX) return '';
  const session = platform.desktopSession();
  if (!session.ok) return session.reason;
  if (!platform.whichCmd('xclip') && !platform.whichCmd('xsel') && !platform.whichCmd('wl-paste')) {
    return 'no clipboard program is installed (Debian/Ubuntu: sudo apt install xclip — or wl-clipboard on Wayland)';
  }
  return '';
}

function clipboardRead() {
  const problem = clipboardProblem();
  if (problem) return `Error: cannot read the clipboard: ${problem}`;
  return platform.clipboardRead() || '(clipboard empty)';
}

function clipboardWrite(args) {
  const content = args?.content;
  if (!content) return 'Error: no content provided';
  const problem = clipboardProblem();
  if (problem) return `Error: cannot write to the clipboard: ${problem}`;
  if (platform.clipboardWrite(content)) {
    return `Copied ${Buffer.byteLength(content)} bytes to clipboard`;
  }
  return 'Error: cannot write to the clipboard (the system clipboard program failed)';
}

function openApp(args) {
  const target = args?.target;
  if (!target) return 'Error: no target provided';
  if (platform.IS_LINUX) {
    const session = platform.desktopSession();
    if (!session.ok) return `Error: cannot open ${target}: ${session.reason}`;
  }
  if (platform.openTarget(target)) {
    return `Opened ${target}`;
  }
  return `Error: failed to open ${target}`;
}

function notify(args) {
  const { title, message } = args || {};
  if (!title || !message) return 'Error: title and message required';
  if (platform.IS_LINUX) {
    const session = platform.desktopSession();
    if (!session.ok) return `Error: cannot show a notification: ${session.reason}`;
    if (!platform.whichCmd('notify-send')) return 'Error: cannot show a notification: notify-send is not installed (Debian/Ubuntu: sudo apt install libnotify-bin)';
  }
  if (platform.notify(title, message) === false) return 'Error: the system did not accept the notification';
  return `Notification sent: ${title}`;
}

function screenshot(args) {
  const shot = platform.captureScreen(args?.region);
  if (shot.path) return `Screenshot saved: ${shot.path}`;
  return `Error: could not take a screenshot: ${shot.error}`;
}

function windowList() {
  return platform.windowList();
}

function windowFocus(args) {
  const app = args?.app;
  if (!app) return 'Error: app name required';
  if (platform.IS_LINUX) {
    const session = platform.desktopSession();
    if (!session.ok) return `Error: cannot switch windows: ${session.reason}`;
    if (!platform.whichCmd('xdotool')) return 'Error: cannot switch windows: xdotool is not installed (Debian/Ubuntu: sudo apt install xdotool)';
  }
  platform.windowFocus(app);
  return `Focused: ${app}`;
}

function applescript(args) {
  if (platform.IS_WIN) return 'AppleScript is not available on Windows. Use powershell_script instead.';
  const script = args?.script;
  if (!script) return 'Error: no script provided';
  try {
    return execSync(`osascript -e '${script.replace(/'/g, "'\\''")}'`, {
      encoding: 'utf-8', timeout: 30000, maxBuffer: 64 * 1024,
    }).trim() || 'Script executed';
  } catch (err) {
    return `Error: ${(err.stderr || err.message).trim()}`;
  }
}

function powershellScript(args) {
  if (!platform.IS_WIN) return 'PowerShell script is not available on this platform. Use applescript or bash instead.';
  const script = args?.script;
  if (!script) return 'Error: no script provided';
  try {
    return execSync(`powershell.exe -NoProfile -Command "${script.replace(/"/g, '\\"')}"`, {
      encoding: 'utf-8', timeout: 30000, maxBuffer: 64 * 1024,
    }).trim() || 'Script executed';
  } catch (err) {
    return `Error: ${(err.stderr || err.message).trim()}`;
  }
}

module.exports = {
  systemInfo, processList, processKill, hardwareInfo, diskUsage,
  netInfo, netConnections, serviceStatus, displayInfo,
  clipboardRead, clipboardWrite, openApp, notify, screenshot,
  windowList, windowFocus, applescript, powershellScript,
};
