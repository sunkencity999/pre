#!/usr/bin/env python3
"""pre-atspi — PRE's Linux UI-automation helper (AT-SPI2 via PyGObject).

Protocol (shared with pre-ax.swift on macOS and pre-uia.ps1 on Windows):
  one JSON request on stdin  ->  one JSON response on stdout, exit 0.
  Every response carries "ok": true|false; failures add "code" and "error".

Commands:
  probe      {}                                      -> { trusted, apps }
  apps       {}                                      -> { apps: [{name,pid,active,windows}], front }
  snapshot   { app?|pid?, window?, max?, deadlineMs? }
                                                     -> { app, window, windows, menus, elements, truncated }
  act        { app|pid, path, role, name, action, value?, window?, windowIndex? }
                                                     -> { did, frame, value? }
  fill       { app|pid, path, role, name, text, clear?, submit? }
                                                     -> { did, value, submitted }
  menu       { app?|pid?, path: [..] }               -> { did } | available items on a miss

Element records are identical to the other platforms: p (path), k (kind),
r (native role), n (name), v (value), f (frame [x,y,w,h]), e (enabled),
c (checked), s (selected), x (expanded), fo (focused).

AT-SPI works over D-Bus, so the tree and the actions are available on both X11
and Wayland. Requires: python3-gi, gir1.2-atspi-2.0, at-spi2-core.
"""

import json
import sys
import time
import warnings

warnings.simplefilter("ignore")


def out(obj):
    sys.stdout.write(json.dumps(obj))
    sys.stdout.flush()
    sys.exit(0)


def fail(code, message, **extra):
    resp = {"ok": False, "code": code, "error": message}
    resp.update(extra)
    out(resp)


try:
    req = json.loads(sys.stdin.read() or "{}")
    if not isinstance(req, dict):
        raise ValueError("not an object")
except Exception:
    fail("bad_request", "expected one JSON object on stdin")

cmd = req.get("cmd", "")

# Longest value text returned for one element (snapshots trim further).
try:
    VALUE_MAX = max(40, min(20000, int(req.get("maxValue") or 400)))
except Exception:
    VALUE_MAX = 400

try:
    import gi

    gi.require_version("Atspi", "2.0")
    from gi.repository import Atspi
except Exception as exc:  # pragma: no cover - depends on the host
    fail(
        "unsupported",
        "AT-SPI bindings not found. Install them with: sudo apt install python3-gi gir1.2-atspi-2.0 at-spi2-core",
        detail=str(exc),
    )

try:
    Atspi.set_timeout(1500, 4000)
except Exception:
    pass

R = Atspi.Role
S = Atspi.StateType


def _role(name):
    return getattr(R, name, None)


# ── Role -> kind ────────────────────────────────────────────────────────────

KIND_BY_ROLE = {}
for _name, _kind in (
    ("PUSH_BUTTON", "button"), ("TOGGLE_BUTTON", "button"), ("PUSH_BUTTON_MENU", "menu"),
    ("LINK", "link"), ("ENTRY", "field"), ("PASSWORD_TEXT", "secure"), ("AUTOCOMPLETE", "field"),
    ("CHECK_BOX", "checkbox"), ("RADIO_BUTTON", "radio"), ("SWITCH", "switch"),
    ("COMBO_BOX", "combo"), ("MENU", "menu"), ("MENU_ITEM", "menuitem"),
    ("CHECK_MENU_ITEM", "menuitem"), ("RADIO_MENU_ITEM", "menuitem"), ("TEAROFF_MENU_ITEM", ""),
    ("SLIDER", "slider"), ("SPIN_BUTTON", "stepper"), ("PAGE_TAB", "tab"),
    ("LIST_ITEM", "row"), ("TABLE_ROW", "row"), ("TREE_ITEM", "row"), ("TABLE_CELL", "row"),
    ("LABEL", "text"), ("STATIC", "text"), ("PARAGRAPH", "text"), ("HEADING", "heading"),
    ("IMAGE", "image"), ("ICON", "image"),
):
    _r = _role(_name)
    if _r is not None:
        KIND_BY_ROLE[_r] = _kind

ROLE_TEXT = _role("TEXT")
ROLE_TERMINAL = _role("TERMINAL")
ROLE_MENU = _role("MENU")
ROLE_MENU_BAR = _role("MENU_BAR")
ROLE_SCROLL_PANE = _role("SCROLL_PANE")
POPUP_ROLES = {r for r in (_role("WINDOW"), _role("POPUP_MENU"), ROLE_MENU) if r is not None}
DIALOG_ROLES = {r for r in (_role("DIALOG"), _role("ALERT"), _role("FILE_CHOOSER"), _role("COLOR_CHOOSER"), _role("FONT_CHOOSER")) if r is not None}
MENU_ITEM_ROLES = {r for r in (ROLE_MENU, _role("MENU_ITEM"), _role("CHECK_MENU_ITEM"), _role("RADIO_MENU_ITEM")) if r is not None}

LEAF_KINDS = {"text", "image", "field", "secure", "slider", "stepper", "checkbox", "radio", "switch", "link", "button", "heading"}
CAPTIONED = {"row", "button", "link", "menuitem", "tab", "checkbox", "radio", "switch", "menu"}


def clean(text, limit=120):
    if not text:
        return ""
    t = " ".join(str(text).replace("\ufffc", " ").split())
    if len(t) > limit:
        t = t[: limit - 1] + "…"
    return t


def has(states, flag):
    try:
        return states.contains(flag)
    except Exception:
        return False


def text_of(acc, limit=200):
    """Contents of an element's Text interface (labels, entries, paragraphs)."""
    try:
        ti = acc.get_text_iface()
        if ti is None:
            return ""
        count = ti.get_character_count()
        if count <= 0:
            return ""
        # Called through the interface class: `ti.get_text(...)` would resolve to
        # the unrelated Atspi.Accessible.get_text().
        return Atspi.Text.get_text(ti, 0, min(count, limit * 2))
    except Exception:
        return ""


def frame_of(acc):
    try:
        comp = acc.get_component_iface()
        if comp is None:
            return None
        ext = comp.get_extents(Atspi.CoordType.SCREEN)
        return [int(ext.x), int(ext.y), int(ext.width), int(ext.height)]
    except Exception:
        return None


def intersects(a, b):
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def children_of(acc, limit=2000):
    try:
        n = min(acc.get_child_count(), limit)
    except Exception:
        return []
    kids = []
    for i in range(n):
        try:
            kids.append(acc.get_child_at_index(i))
        except Exception:
            kids.append(None)
    return kids


class Node:
    __slots__ = ("acc", "role", "role_name", "states", "name", "desc", "frame")

    def __init__(self, acc):
        self.acc = acc
        self.role = acc.get_role()
        self.role_name = acc.get_role_name() or ""
        self.states = acc.get_state_set()
        self.name = acc.get_name() or ""
        self.desc = acc.get_description() or ""
        self.frame = frame_of(acc)

    @property
    def showing(self):
        return has(self.states, S.SHOWING) and has(self.states, S.VISIBLE)

    @property
    def enabled(self):
        # GTK3 sets ENABLED + SENSITIVE; GTK4 sets only SENSITIVE.
        return has(self.states, S.SENSITIVE) or has(self.states, S.ENABLED)


def fetch(acc):
    if acc is None:
        return None
    try:
        return Node(acc)
    except Exception:
        return None


def kind_of(node):
    if node.role == ROLE_TEXT or node.role == ROLE_TERMINAL:
        return "field" if has(node.states, S.EDITABLE) else "text"
    return KIND_BY_ROLE.get(node.role, "")


def descendant_text(acc, depth, parts, budget):
    if depth <= 0 or len(parts) >= 4 or budget[0] <= 0:
        return
    for child in children_of(acc, 30):
        if len(parts) >= 4 or budget[0] <= 0:
            return
        budget[0] -= 1
        n = fetch(child)
        if n is None:
            continue
        k = kind_of(n)
        if k in ("text", "heading"):
            t = clean(n.name or text_of(child, 60), 60)
            if t:
                parts.append(t)
        elif k in ("button", "field", "checkbox", "combo"):
            continue
        else:
            descendant_text(child, depth - 1, parts, budget)


def labelled_by(acc):
    try:
        for rel in acc.get_relation_set() or []:
            if rel.get_relation_type() == Atspi.RelationType.LABELLED_BY and rel.get_n_targets() > 0:
                target = rel.get_target(0)
                return clean(target.get_name() or text_of(target, 80))
    except Exception:
        pass
    return ""


def label_of(node, kind):
    label = ""
    if kind == "text":
        label = clean(text_of(node.acc), 200)
    if not label:
        label = clean(node.name)
    if not label:
        label = labelled_by(node.acc)
    if not label and kind == "heading":
        label = clean(text_of(node.acc), 200)
    if not label:
        label = clean(node.desc)
    if not label and kind not in ("field", "secure", "text", "image"):
        parts = []
        descendant_text(node.acc, 4, parts, [40])
        label = clean(" · ".join(parts))
    return label


# ── Apps and windows ────────────────────────────────────────────────────────

def desktop_apps():
    desktop = Atspi.get_desktop(0)
    apps = []
    for app in children_of(desktop, 200):
        if app is None:
            continue
        try:
            apps.append((app, app.get_name() or "", app.get_process_id()))
        except Exception:
            continue
    return apps


def app_windows(app):
    wins = []
    for i, win in enumerate(children_of(app, 60)):
        n = fetch(win)
        if n is not None:
            wins.append((i, n))
    return wins


def proc_name(pid):
    try:
        with open("/proc/%d/comm" % pid) as fh:
            return fh.read().strip().lower()
    except Exception:
        return ""


def find_app(name, pid):
    apps = desktop_apps()
    if pid:
        for app, _, p in apps:
            if p == pid:
                return app
        return None
    if name:
        q = name.lower().strip()
        for test in (
            lambda n, p: n == q,
            lambda n, p: proc_name(p) == q,
            lambda n, p: bool(n) and q in n,
            lambda n, p: bool(n) and len(n) >= 3 and n in q,
            lambda n, p: bool(proc_name(p)) and (q in proc_name(p) or proc_name(p) in q.replace(" ", "-")),
        ):
            for app, n, p in apps:
                if test(n.lower(), p):
                    return app
        # Fall back to a window title match ("Text Editor" -> gedit).
        for app, _, _ in apps:
            for _, wn in app_windows(app):
                if wn.showing and q in wn.name.lower():
                    return app
        return None
    # No target: the app that owns the active window.
    for app, _, _ in apps:
        for _, wn in app_windows(app):
            if has(wn.states, S.ACTIVE):
                return app
    for app, _, _ in apps:
        if any(wn.showing for _, wn in app_windows(app)):
            return app
    return None


def pick_window(app, title=None, index=None):
    """The window to operate on: an open popup, a named window, a modal dialog,
    the active window, or the first one showing."""
    wins = [(i, n) for i, n in app_windows(app) if n.showing]
    if not wins:
        return None
    if title:
        t = title.lower()
        if index is not None:
            for i, n in wins:
                if i == index and n.name.lower() == t:
                    return i, n
        for i, n in wins:
            if n.name.lower() == t:
                return i, n
        for i, n in wins:
            if t in n.name.lower():
                return i, n
    for i, n in wins:
        if n.role in POPUP_ROLES and n.role != _role("FRAME") and children_of(n.acc, 1):
            return i, n
    for i, n in wins:
        if n.role in DIALOG_ROLES and (has(n.states, S.MODAL) or has(n.states, S.ACTIVE)):
            return i, n
    for i, n in wins:
        if has(n.states, S.ACTIVE):
            return i, n
    for i, n in wins:
        if n.role in DIALOG_ROLES:
            return i, n
    return wins[0]


def app_info(app):
    try:
        return {"name": app.get_name() or "", "pid": app.get_process_id()}
    except Exception:
        return {"name": "", "pid": 0}


def target_app():
    name = req.get("app")
    app = find_app(name, req.get("pid"))
    if app is None:
        running = sorted({n for _, n, _ in desktop_apps() if n})
        if not running:
            fail(
                "no_app",
                "No accessible applications found. Make sure the accessibility bus is on: "
                "gsettings set org.gnome.desktop.interface toolkit-accessibility true (then restart the app).",
            )
        fail("no_app", ('No running app matches "%s".' % name) if name else "No active app.", running=running)
    return app


# ── Snapshot traversal ──────────────────────────────────────────────────────

class Walk:
    def __init__(self, max_elements, max_nodes, deadline_ms):
        self.elements = []
        self.visited = 0
        self.truncated = False
        self.texts = 0
        self.max_elements = max_elements
        self.max_nodes = max_nodes
        self.max_texts = max(20, max_elements // 2)
        self.deadline = time.monotonic() + deadline_ms / 1000.0

    @property
    def exhausted(self):
        return len(self.elements) >= self.max_elements or self.visited >= self.max_nodes or time.monotonic() > self.deadline

    def record(self, node, kind, label, path):
        rec = {"p": path, "k": kind, "r": node.role_name, "n": label, "f": node.frame or [], "e": node.enabled}
        st = node.states
        if kind == "field":
            rec["v"] = clean(text_of(node.acc, 160), 160)
        elif kind == "combo":
            value = clean(text_of(node.acc, 80), 80)
            if not value:
                parts = []
                descendant_text(node.acc, 3, parts, [20])
                value = clean(parts[0], 80) if parts else ""
            if value and value != label:
                rec["v"] = value
        elif kind in ("slider", "stepper"):
            try:
                vi = node.acc.get_value_iface()
                if vi is not None:
                    rec["v"] = ("%g" % vi.get_current_value())
            except Exception:
                pass
        if kind in ("checkbox", "radio", "switch") or (kind in ("menuitem", "button") and has(st, S.CHECKABLE)):
            rec["c"] = has(st, S.CHECKED)
        elif kind == "button" and node.role == _role("TOGGLE_BUTTON"):
            rec["c"] = has(st, S.CHECKED) or has(st, S.PRESSED)
        if kind in ("row", "tab", "menu") and has(st, S.SELECTED):
            rec["s"] = True
        if has(st, S.EXPANDABLE):
            rec["x"] = has(st, S.EXPANDED)
        if has(st, S.FOCUSED):
            rec["fo"] = True
        self.elements.append(rec)

    def walk(self, acc, path, depth, clip, suppress_text):
        if self.exhausted:
            self.truncated = True
            return
        node = fetch(acc)
        if node is None:
            return
        self.visited += 1

        frame = node.frame
        has_area = bool(frame) and frame[2] > 0 and frame[3] > 0
        if has_area and clip and not intersects(frame, clip):
            return
        kind = kind_of(node)
        # A closed menu keeps its items in the tree; only an open one is showing.
        if depth > 0 and not node.showing and node.role != ROLE_MENU_BAR:
            return

        emitted = False
        child_suppress = suppress_text
        if kind:
            label = label_of(node, kind)
            if kind in ("text", "heading"):
                if not suppress_text and has_area and label and self.texts < self.max_texts:
                    self.texts += 1
                    self.record(node, kind, label, path)
                    emitted = True
            elif kind == "image":
                pass
            elif kind in ("field", "secure", "combo", "slider", "stepper"):
                if has_area:
                    self.record(node, kind, label, path)
                    emitted = True
            elif has_area and label:
                self.record(node, kind, label, path)
                emitted = True
            if emitted and kind in CAPTIONED:
                child_suppress = True

        if kind in LEAF_KINDS or depth >= 60:
            return
        if kind == "menu":
            # Descend only into a menu that is actually open.
            kids = children_of(acc, 3)
            first = [fetch(k) for k in kids]
            if not any(n is not None and n.showing for n in first):
                return

        child_clip = clip
        if node.role == ROLE_SCROLL_PANE and has_area:
            if clip:
                x1, y1 = max(clip[0], frame[0]), max(clip[1], frame[1])
                x2 = min(clip[0] + clip[2], frame[0] + frame[2])
                y2 = min(clip[1] + clip[3], frame[1] + frame[3])
                child_clip = [x1, y1, max(0, x2 - x1), max(0, y2 - y1)]
            else:
                child_clip = frame

        for i, child in enumerate(children_of(acc)):
            if child is None:
                continue
            self.walk(child, path + "." + str(i), depth + 1, child_clip, child_suppress)
            if self.exhausted:
                self.truncated = True
                return


# ── Resolving a path back to a live element ─────────────────────────────────

def resolve(app, path, role, name):
    picked = pick_window(app, req.get("window"), req.get("windowIndex"))
    if picked is None:
        return None, None
    _, root = picked
    tail = path.split("/", 1)[1] if "/" in path else ""
    cur = root.acc
    for part in [p for p in tail.split(".") if p != ""]:
        try:
            idx = int(part)
            cur = cur.get_child_at_index(idx) if 0 <= idx < cur.get_child_count() else None
        except Exception:
            cur = None
        if cur is None:
            break
    node = fetch(cur)
    if node is not None and node.role_name == role:
        if not name or label_of(node, kind_of(node)) == name:
            return node, True

    if not name:
        return None, None
    deadline = time.monotonic() + 2.5
    queue = [root.acc]
    seen = 0
    loose = None
    lname = name.lower()
    while queue and seen < 3000 and time.monotonic() < deadline:
        acc = queue.pop(0)
        seen += 1
        n = fetch(acc)
        if n is None:
            continue
        if n.role_name == role:
            label = label_of(n, kind_of(n))
            if label == name:
                return n, False
            if loose is None and label.lower() == lname:
                loose = n
        queue.extend(k for k in children_of(acc) if k is not None)
    return loose, False


def action_names(acc):
    try:
        ai = acc.get_action_iface()
        if ai is None:
            return None, []
        names = []
        for i in range(ai.get_n_actions()):
            try:
                names.append((Atspi.Action.get_name(ai, i) or "").lower())
            except Exception:
                try:
                    names.append((ai.get_action_name(i) or "").lower())
                except Exception:
                    names.append("")
        return ai, names
    except Exception:
        return None, []


def do_named(acc, wanted):
    """Run the first available action from `wanted`. Returns its name or ''."""
    ai, names = action_names(acc)
    if ai is None:
        return ""
    for want in wanted:
        if want in names:
            try:
                if ai.do_action(names.index(want)):
                    return want
            except Exception:
                continue
    return ""


PRESS_ACTIONS = ("click", "press", "activate", "jump", "toggle", "open", "select", "expand or contract")


def current_value(node):
    kind = kind_of(node)
    if kind == "secure":
        return None
    if kind in ("slider", "stepper"):
        try:
            vi = node.acc.get_value_iface()
            return "%g" % vi.get_current_value() if vi is not None else None
        except Exception:
            return None
    value = text_of(node.acc, VALUE_MAX)
    return clean(value, VALUE_MAX) if value else ""


# ── Commands ────────────────────────────────────────────────────────────────

if cmd == "probe":
    apps = desktop_apps()
    out({"ok": True, "trusted": True, "apps": len(apps)})

elif cmd == "apps":
    listing = []
    front = ""
    for app, name, pid in desktop_apps():
        wins = [(i, n) for i, n in app_windows(app) if n.showing]
        if not wins:
            continue
        active = any(has(n.states, S.ACTIVE) for _, n in wins)
        if active:
            front = name
        listing.append({"name": name, "pid": pid, "active": active, "windows": [clean(n.name, 80) for _, n in wins[:6] if n.name]})
    out({"ok": True, "apps": listing, "front": front})

elif cmd == "snapshot":
    started = time.monotonic()
    app = target_app()
    walker = Walk(int(req.get("max") or 220), int(req.get("maxNodes") or 5000), int(req.get("deadlineMs") or 3500))
    response = {"ok": True, "app": app_info(app)}
    wins = [(i, n) for i, n in app_windows(app) if n.showing]
    response["windows"] = [clean(n.name, 80) for _, n in wins[:12]]
    picked = pick_window(app, req.get("window"))
    if picked is None:
        response.update({"root": "none", "elements": [], "truncated": False})
        out(response)
    index, win = picked
    walker.walk(win.acc, "w/", 0, win.frame if win.frame and win.frame[2] > 0 else None, False)
    for rec in walker.elements:
        rec["p"] = rec["p"].replace("/.", "/")
    response["root"] = "menu" if win.role in POPUP_ROLES and win.role != _role("FRAME") else "window"
    response["window"] = {"title": clean(win.name, 80), "index": index, "frame": win.frame or []}
    # Top-level menu names, when the app has a classic menu bar.
    menus = []
    queue = [(win.acc, 0)]
    seen = 0
    while queue and seen < 150 and not menus:
        acc, depth = queue.pop(0)
        seen += 1
        n = fetch(acc)
        if n is None:
            continue
        if n.role == ROLE_MENU_BAR:
            menus = [clean(k.get_name(), 40) for k in children_of(acc, 30) if k is not None and k.get_name()]
            break
        if depth < 6:
            queue.extend((k, depth + 1) for k in children_of(acc, 40) if k is not None)
    if menus:
        response["menus"] = menus
    # GTK4 (and some Wayland sessions) report every element at the window
    # origin. Say so, so the caller never clicks by position there.
    origins = [tuple(e["f"][:2]) for e in walker.elements if len(e["f"]) == 4 and e["f"][2] > 0]
    if len(origins) >= 4 and max(origins.count(o) for o in set(origins)) >= 0.8 * len(origins):
        response["frames"] = False
    response["elements"] = walker.elements
    response["truncated"] = walker.truncated
    response["ms"] = int((time.monotonic() - started) * 1000)
    out(response)

elif cmd in ("act", "fill"):
    app = target_app()
    node, exact = resolve(app, req.get("path") or "w/", req.get("role") or "", req.get("name") or "")
    if node is None:
        fail("stale", "That element is no longer on screen. Look again and use the new element numbers.")
    acc = node.acc
    frame = node.frame or []
    kind = kind_of(node)
    did = ""

    if cmd == "fill":
        if not node.enabled:
            fail("disabled", "That field is disabled.", frame=frame)
        text = req.get("text") or ""
        try:
            comp = acc.get_component_iface()
            if comp is not None:
                comp.grab_focus()
        except Exception:
            pass
        try:
            et = acc.get_editable_text_iface()
        except Exception:
            et = None
        if et is None:
            fail("no_action", "This field cannot be filled directly — click its position, then type.", frame=frame)
        try:
            if req.get("clear", True):
                ok = et.set_text_contents(text)
            else:
                ti = acc.get_text_iface()
                end = ti.get_character_count() if ti is not None else 0
                ok = et.insert_text(end, text, len(text.encode("utf-8")))
        except Exception as exc:
            fail("no_action", "Filling the field failed (%s) — click its position, then type." % exc, frame=frame)
        if not ok:
            fail("no_action", "The field rejected the text — click its position, then type.", frame=frame)
        time.sleep(0.08)
        response = {"ok": True, "did": "set_value", "frame": frame, "exact": bool(exact)}
        value = current_value(node)
        if value is not None:
            response["value"] = value
        if req.get("submit"):
            # GTK entries expose Enter as an "activate" action; otherwise the
            # caller presses Return through the keyboard backend.
            response["submitted"] = bool(do_named(acc, ("activate",)))
        out(response)

    action = req.get("action") or "press"
    if action == "press":
        if not node.enabled:
            fail("disabled", "That control is disabled.", frame=frame)
        did = do_named(acc, PRESS_ACTIONS)
        if not did:
            ai, names = action_names(acc)
            if ai is not None and names:
                try:
                    if ai.do_action(0):
                        did = names[0] or "action"
                except Exception:
                    pass
        if not did and kind == "row":
            try:
                parent = acc.get_parent()
                si = parent.get_selection_iface() if parent is not None else None
                if si is not None and si.select_child(acc.get_index_in_parent()):
                    did = "select"
            except Exception:
                pass
        if not did:
            fail("no_action", "This element has no press action — click its position instead.", frame=frame)

    elif action == "focus":
        try:
            comp = acc.get_component_iface()
            if comp is not None and comp.grab_focus():
                did = "focus"
        except Exception:
            pass
        if not did:
            fail("no_action", "Could not focus the element — click its position instead.", frame=frame)

    elif action == "set_value":
        value = req.get("value")
        try:
            if kind in ("slider", "stepper"):
                vi = acc.get_value_iface()
                if vi is not None and vi.set_current_value(float(value)):
                    did = "set_value"
            else:
                et = acc.get_editable_text_iface()
                if et is not None and et.set_text_contents(str(value if value is not None else "")):
                    did = "set_value"
        except Exception:
            pass
        if not did:
            fail("no_action", "This element's value cannot be set directly.", frame=frame)

    elif action == "toggle":
        current = has(node.states, S.CHECKED) or has(node.states, S.PRESSED)
        want = req.get("value")
        want = (not current) if want is None else bool(want)
        if current == want:
            did = "already"
        else:
            did = do_named(acc, ("click", "toggle", "press", "activate"))
            if not did:
                fail("no_action", "This control cannot be toggled directly — click its position instead.", frame=frame)

    elif action in ("expand", "collapse"):
        want = action == "expand"
        if has(node.states, S.EXPANDED) == want:
            did = "already"
        else:
            did = do_named(acc, ("expand or contract", "expand", "collapse", "activate", "click", "press"))
            if not did:
                fail("no_action", "This element cannot be expanded directly.", frame=frame)

    elif action == "show_menu":
        did = do_named(acc, ("menu", "show menu", "popup"))
        if not did:
            fail("no_action", "No context menu action — right-click its position instead.", frame=frame)

    elif action == "scroll_to":
        try:
            comp = acc.get_component_iface()
            if comp is not None and comp.scroll_to(Atspi.ScrollType.ANYWHERE):
                did = "scroll_to"
        except Exception:
            pass
        if not did:
            fail("no_action", "This element cannot be scrolled into view directly.", frame=frame)

    elif action == "info":
        did = "info"

    else:
        fail("bad_request", 'Unknown act action "%s".' % action)

    response = {"ok": True, "did": did, "frame": frame, "exact": bool(exact)}
    if action != "press":
        time.sleep(0.06)
        fresh = fetch(acc)
        if fresh is not None:
            value = current_value(fresh)
            if value is not None:
                response["value"] = value
            response["focused"] = has(fresh.states, S.FOCUSED)
    out(response)

elif cmd == "menu":
    app = target_app()
    picked = pick_window(app, req.get("window"))
    if picked is None:
        fail("no_window", "The app has no open window.")
    _, win = picked
    bar = None
    queue = [(win.acc, 0)]
    seen = 0
    while queue and seen < 400:
        acc, depth = queue.pop(0)
        seen += 1
        n = fetch(acc)
        if n is None:
            continue
        if n.role == ROLE_MENU_BAR:
            bar = acc
            break
        if depth < 8:
            queue.extend((k, depth + 1) for k in children_of(acc, 60) if k is not None)
    if bar is None:
        fail("no_menu", "This app has no classic menu bar. Use see, then click its menu button (often ☰ or ⋮) and pick the item.")

    def norm(s):
        return (s or "").lower().replace("…", "").replace("...", "").replace("_", "").strip()

    def items_of(acc):
        found = []
        for child in children_of(acc, 200):
            n = fetch(child)
            if n is None:
                continue
            if n.role in MENU_ITEM_ROLES and n.name:
                found.append(n)
            elif n.role not in MENU_ITEM_ROLES and not n.name:
                found.extend(items_of(child))   # unnamed wrapper around the items
        return found

    def titles(nodes):
        return [clean(n.name, 80) + ("" if n.enabled else " (disabled)") for n in nodes][:80]

    path = req.get("path") or []
    level = items_of(bar)
    if not path:
        out({"ok": True, "menus": titles(level)})
    current = None
    for i, segment in enumerate(path):
        want = norm(segment)
        current = next((n for n in level if norm(n.name) == want), None) or next((n for n in level if norm(n.name).startswith(want)), None)
        if current is None:
            where = (" in " + " > ".join(path[:i])) if i else " in the menu bar"
            fail("no_item", 'No menu item "%s"%s.' % (segment, where), available=titles(level), at=path[:i])
        if i < len(path) - 1:
            level = items_of(current.acc)
            if not level:
                fail("no_item", '"%s" has no submenu.' % segment, at=path[: i + 1])
    sub = items_of(current.acc)
    if sub and (req.get("list") or len(path) == 1):
        out({"ok": True, "did": "list", "items": titles(sub), "at": path})
    if not current.enabled:
        fail("disabled", 'The menu item "%s" is disabled right now.' % " > ".join(path))
    did = do_named(current.acc, ("click", "activate", "press"))
    if not did:
        fail("no_action", "The menu item could not be chosen.")
    out({"ok": True, "did": did, "item": clean(current.name, 80)})

else:
    fail("bad_request", 'Unknown command "%s".' % cmd)
