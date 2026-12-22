// pre-ax — PRE's macOS UI-automation helper (Accessibility API + CGEvent).
//
// Protocol (shared with pre-uia.ps1 on Windows and pre-atspi.py on Linux):
//   one JSON request on stdin  →  one JSON response on stdout, exit 0.
//   Every response carries "ok": true|false; failures add "code" and "error".
//
// Commands:
//   probe      { prompt? }                          → { trusted }
//   apps       {}                                   → { apps: [{name,pid,active,windows}], front }
//   activate   { app?|pid?, window? }               → { app, pid }
//   snapshot   { app?|pid?, window?, max?, deadlineMs? }
//                                                   → { app, window, windows, menus, elements, truncated }
//   act        { pid, root, path, role, name, action, value? }
//                                                   → { did, frame, value? }
//   menu       { app?|pid?, path: [..] }            → { did } | available items on a miss
//   type       { pid?, text, clear?, submit? }      → { typed }
//   key        { pid?, key }                        → { key }
//   mouse      { op: click|double|right|move|drag|scroll|cursor, x, y, ... }
//
// Element records in a snapshot ("elements"):
//   p  path     root tag + child indexes, e.g. "w/0.3.1" — re-resolved by `act`
//   k  kind     button|link|field|secure|checkbox|radio|switch|tab|combo|menu|
//               menuitem|slider|stepper|disclosure|row|text|heading|image
//   r  role     native AX role (used to verify the path still points at the same thing)
//   n  name     human label          v  value        f  frame [x,y,w,h] (screen points)
//   e  enabled  c  checked           s  selected     x  expanded      fo focused
//
// Built on demand by ui-automation.js (swiftc -O) and cached under ~/.pre/bin/.

import Cocoa
import ApplicationServices

// MARK: - JSON I/O

func out(_ obj: [String: Any]) -> Never {
  if let data = try? JSONSerialization.data(withJSONObject: obj, options: []) {
    FileHandle.standardOutput.write(data)
  } else {
    FileHandle.standardOutput.write("{\"ok\":false,\"code\":\"encode\",\"error\":\"could not encode response\"}".data(using: .utf8)!)
  }
  exit(0)
}

func fail(_ code: String, _ message: String, _ extra: [String: Any] = [:]) -> Never {
  var o: [String: Any] = ["ok": false, "code": code, "error": message]
  for (k, v) in extra { o[k] = v }
  out(o)
}

let reqData = FileHandle.standardInput.readDataToEndOfFile()
guard let req = (try? JSONSerialization.jsonObject(with: reqData, options: [])) as? [String: Any] else {
  fail("bad_request", "expected one JSON object on stdin")
}
let cmd = (req["cmd"] as? String) ?? ""

func rStr(_ k: String) -> String? {
  if let s = req[k] as? String, !s.isEmpty { return s }
  return nil
}
func rInt(_ k: String) -> Int? { return (req[k] as? NSNumber)?.intValue }
func rDouble(_ k: String) -> Double? { return (req[k] as? NSNumber)?.doubleValue }
func rBool(_ k: String, _ d: Bool) -> Bool { return (req[k] as? NSNumber)?.boolValue ?? d }

// MARK: - AX primitives

func axAttr(_ el: AXUIElement, _ name: String) -> CFTypeRef? {
  var v: CFTypeRef?
  return AXUIElementCopyAttributeValue(el, name as CFString, &v) == .success ? v : nil
}

func asString(_ v: CFTypeRef?) -> String? {
  guard let v = v else { return nil }
  if let s = v as? String { return s }
  if let a = v as? NSAttributedString { return a.string }
  if let n = v as? NSNumber { return n.stringValue }
  if let u = v as? URL { return u.absoluteString }
  return nil
}

func asBool(_ v: CFTypeRef?) -> Bool? {
  guard let v = v else { return nil }
  if let n = v as? NSNumber { return n.boolValue }
  return nil
}

func asElement(_ v: CFTypeRef?) -> AXUIElement? {
  guard let v = v, CFGetTypeID(v) == AXUIElementGetTypeID() else { return nil }
  return (v as! AXUIElement)
}

func asElements(_ v: CFTypeRef?) -> [AXUIElement] {
  guard let v = v, CFGetTypeID(v) == CFArrayGetTypeID() else { return [] }
  let arr = v as! [AnyObject]
  var result: [AXUIElement] = []
  result.reserveCapacity(arr.count)
  for item in arr where CFGetTypeID(item) == AXUIElementGetTypeID() {
    result.append(item as! AXUIElement)
  }
  return result
}

func isAXError(_ v: CFTypeRef) -> Bool {
  if CFGetTypeID(v) == AXValueGetTypeID() { return AXValueGetType(v as! AXValue) == .axError }
  return v is NSNull
}

func asPoint(_ v: CFTypeRef?) -> CGPoint? {
  guard let v = v, CFGetTypeID(v) == AXValueGetTypeID() else { return nil }
  var p = CGPoint.zero
  return AXValueGetValue(v as! AXValue, .cgPoint, &p) ? p : nil
}

func asSize(_ v: CFTypeRef?) -> CGSize? {
  guard let v = v, CFGetTypeID(v) == AXValueGetTypeID() else { return nil }
  var s = CGSize.zero
  return AXValueGetValue(v as! AXValue, .cgSize, &s) ? s : nil
}

func axChildren(_ el: AXUIElement) -> [AXUIElement] { return asElements(axAttr(el, kAXChildrenAttribute)) }
func axRole(_ el: AXUIElement) -> String { return asString(axAttr(el, kAXRoleAttribute)) ?? "" }

func axFrame(_ el: AXUIElement) -> CGRect? {
  guard let p = asPoint(axAttr(el, kAXPositionAttribute)), let s = asSize(axAttr(el, kAXSizeAttribute)) else { return nil }
  return CGRect(origin: p, size: s)
}

func axActions(_ el: AXUIElement) -> [String] {
  var names: CFArray?
  guard AXUIElementCopyActionNames(el, &names) == .success, let arr = names as? [String] else { return [] }
  return arr
}

func frameArr(_ r: CGRect?) -> [Int] {
  guard let r = r else { return [] }
  return [Int(r.origin.x.rounded()), Int(r.origin.y.rounded()), Int(r.size.width.rounded()), Int(r.size.height.rounded())]
}

func clean(_ s: String?, max: Int = 120) -> String {
  guard let s = s else { return "" }
  var t = s.replacingOccurrences(of: "\u{FFFC}", with: " ")
  t = t.components(separatedBy: .whitespacesAndNewlines).filter { !$0.isEmpty }.joined(separator: " ")
  if t.count > max { t = String(t.prefix(max - 1)) + "…" }
  return t
}

// MARK: - Batched node fetch (one IPC round-trip per element)

let batchNames: [String] = [
  kAXRoleAttribute, kAXSubroleAttribute, kAXTitleAttribute, kAXDescriptionAttribute,
  kAXValueAttribute, kAXEnabledAttribute, kAXFocusedAttribute, kAXPositionAttribute,
  kAXSizeAttribute, kAXHelpAttribute, "AXPlaceholderValue", "AXIdentifier",
  kAXSelectedAttribute, kAXTitleUIElementAttribute, "AXExpanded", kAXChildrenAttribute,
]

struct Node {
  var role = ""
  var subrole = ""
  var title = ""
  var desc = ""
  var value: CFTypeRef? = nil
  var enabled = true
  var focused = false
  var frame: CGRect? = nil
  var help = ""
  var placeholder = ""
  var identifier = ""
  var selected: Bool? = nil
  var titleUI: AXUIElement? = nil
  var expanded: Bool? = nil
  var children: [AXUIElement] = []
}

func fetch(_ el: AXUIElement) -> Node? {
  var vals: CFArray?
  let err = AXUIElementCopyMultipleAttributeValues(el, batchNames as CFArray, AXCopyMultipleAttributeOptions(rawValue: 0), &vals)
  guard err == .success, let arr = vals as? [AnyObject], arr.count == batchNames.count else { return nil }
  func v(_ i: Int) -> CFTypeRef? {
    let x = arr[i] as CFTypeRef
    return isAXError(x) ? nil : x
  }
  var n = Node()
  n.role = asString(v(0)) ?? ""
  n.subrole = asString(v(1)) ?? ""
  n.title = asString(v(2)) ?? ""
  n.desc = asString(v(3)) ?? ""
  n.value = v(4)
  n.enabled = asBool(v(5)) ?? true
  n.focused = asBool(v(6)) ?? false
  if let p = asPoint(v(7)), let s = asSize(v(8)) { n.frame = CGRect(origin: p, size: s) }
  n.help = asString(v(9)) ?? ""
  n.placeholder = asString(v(10)) ?? ""
  n.identifier = asString(v(11)) ?? ""
  n.selected = asBool(v(12))
  n.titleUI = asElement(v(13))
  n.expanded = asBool(v(14))
  n.children = asElements(v(15))
  return n
}

// MARK: - Role → kind, labels

let windowButtonSubroles: Set<String> = ["AXCloseButton", "AXMinimizeButton", "AXZoomButton", "AXFullScreenButton", "AXToolbarButton"]

func kindOf(_ n: Node, inTabGroup: Bool) -> String {
  switch n.role {
  case "AXButton":
    if windowButtonSubroles.contains(n.subrole) { return "" }
    return "button"
  case "AXLink": return "link"
  case "AXTextField": return n.subrole == "AXSecureTextField" ? "secure" : "field"
  case "AXTextArea", "AXSearchField": return "field"
  case "AXComboBox", "AXPopUpButton": return "combo"
  case "AXCheckBox": return (n.subrole == "AXSwitch" || n.subrole == "AXToggle") ? "switch" : "checkbox"
  case "AXSwitch": return "switch"
  case "AXRadioButton": return (inTabGroup || n.subrole == "AXTabButton") ? "tab" : "radio"
  case "AXMenuButton", "AXMenuBarItem": return "menu"
  case "AXMenuItem": return "menuitem"
  case "AXSlider": return "slider"
  case "AXIncrementor": return "stepper"
  case "AXDisclosureTriangle": return "disclosure"
  case "AXRow": return "row"
  case "AXStaticText": return "text"
  case "AXHeading": return "heading"
  case "AXImage": return "image"
  case "AXColorWell", "AXDockItem": return "button"
  default: return ""
  }
}

/// Text found inside an element — used to label rows, links and buttons that
/// carry their caption as child static text rather than as a title.
func descendantText(_ el: AXUIElement, depth: Int, parts: inout [String], budget: inout Int) {
  if depth <= 0 || parts.count >= 4 || budget <= 0 { return }
  for child in axChildren(el) {
    if parts.count >= 4 || budget <= 0 { return }
    budget -= 1
    let role = axRole(child)
    if role == "AXStaticText" {
      let t = clean(asString(axAttr(child, kAXValueAttribute)), max: 60)
      if !t.isEmpty { parts.append(t) }
    } else if role == "AXImage" {
      let t = clean(asString(axAttr(child, kAXDescriptionAttribute)), max: 40)
      if !t.isEmpty && parts.isEmpty { parts.append(t) }
    } else if role == "AXButton" || role == "AXTextField" || role == "AXCheckBox" || role == "AXPopUpButton" {
      continue // interactive children are listed on their own
    } else {
      descendantText(child, depth: depth - 1, parts: &parts, budget: &budget)
    }
  }
}

func labelOf(_ el: AXUIElement, _ n: Node, kind: String) -> String {
  // Static text *is* its value; a description such as "Edit field" only names it.
  var label = (kind == "text") ? clean(asString(n.value), max: 200) : ""
  if label.isEmpty { label = clean(n.title) }
  if label.isEmpty { label = clean(n.desc) }
  if label.isEmpty, let t = n.titleUI {
    label = clean(asString(axAttr(t, kAXTitleAttribute)))
    if label.isEmpty { label = clean(asString(axAttr(t, kAXValueAttribute))) }
  }
  if label.isEmpty && (kind == "text" || kind == "heading") { label = clean(asString(n.value), max: 200) }
  if label.isEmpty { label = clean(n.placeholder) }
  if label.isEmpty && kind != "field" && kind != "secure" && kind != "text" && kind != "image" && !n.children.isEmpty {
    var parts: [String] = []
    var budget = 40
    descendantText(el, depth: 4, parts: &parts, budget: &budget)
    label = clean(parts.joined(separator: " · "))
  }
  if label.isEmpty { label = clean(n.help) }
  if label.isEmpty && !n.identifier.isEmpty && !n.identifier.hasPrefix("_") && n.identifier.count < 40 {
    label = clean(n.identifier)
  }
  return label
}

// MARK: - Apps and windows

func runningApps() -> [NSRunningApplication] {
  return NSWorkspace.shared.runningApplications.filter { $0.activationPolicy == .regular }
}

func findApp(name: String?, pid: Int?) -> NSRunningApplication? {
  if let pid = pid, pid > 0 { return NSRunningApplication(processIdentifier: pid_t(pid)) }
  guard let name = name else { return NSWorkspace.shared.frontmostApplication }
  let q = name.lowercased().replacingOccurrences(of: ".app", with: "")
  let apps = runningApps()
  func lname(_ a: NSRunningApplication) -> String { return (a.localizedName ?? "").lowercased() }
  if let a = apps.first(where: { lname($0) == q }) { return a }
  if let a = apps.first(where: { ($0.bundleURL?.deletingPathExtension().lastPathComponent.lowercased() ?? "") == q }) { return a }
  if let a = apps.first(where: { ($0.bundleIdentifier ?? "").lowercased() == q }) { return a }
  if let a = apps.first(where: { !lname($0).isEmpty && lname($0).contains(q) }) { return a }
  // "Apple Notes" → Notes, "Microsoft Word" → Word
  if let a = apps.first(where: { lname($0).count >= 3 && q.contains(lname($0)) }) { return a }
  if let a = apps.first(where: { ($0.bundleIdentifier ?? "").lowercased().hasSuffix("." + q) }) { return a }
  return nil
}

func appElement(_ app: NSRunningApplication) -> AXUIElement {
  let el = AXUIElementCreateApplication(app.processIdentifier)
  AXUIElementSetMessagingTimeout(el, 2.0)
  return el
}

func windowTitle(_ w: AXUIElement) -> String { return clean(asString(axAttr(w, kAXTitleAttribute)), max: 80) }

/// Pick the window to operate on: an explicit title match, else the focused /
/// main window, else the first one that is not minimised.
func pickWindow(_ appEl: AXUIElement, title: String?, index: Int?) -> (AXUIElement, Int)? {
  let wins = asElements(axAttr(appEl, kAXWindowsAttribute))
  if wins.isEmpty { return nil }
  if let title = title?.lowercased(), !title.isEmpty {
    if let idx = index, idx >= 0, idx < wins.count, windowTitle(wins[idx]).lowercased() == title { return (wins[idx], idx) }
    if let i = wins.firstIndex(where: { windowTitle($0).lowercased() == title }) { return (wins[i], i) }
    if let i = wins.firstIndex(where: { windowTitle($0).lowercased().contains(title) }) { return (wins[i], i) }
  }
  for attrName in [kAXFocusedWindowAttribute, kAXMainWindowAttribute] {
    if let w = asElement(axAttr(appEl, attrName)) {
      if let i = wins.firstIndex(where: { CFEqual($0, w) }) { return (wins[i], i) }
      return (w, 0)
    }
  }
  if let i = wins.firstIndex(where: { asBool(axAttr($0, kAXMinimizedAttribute)) != true }) { return (wins[i], i) }
  return (wins[0], 0)
}

/// An open menu (menu-bar menu, context menu or pop-up list) takes priority over
/// the window: while it is up, it is the only thing the user can interact with.
func openMenu(_ appEl: AXUIElement) -> AXUIElement? {
  // Menu-bar menus: the selected menu-bar item owns the open menu.
  if let bar = asElement(axAttr(appEl, kAXMenuBarAttribute)) {
    for item in axChildren(bar) where asBool(axAttr(item, kAXSelectedAttribute)) == true {
      if let menu = axChildren(item).first(where: { axRole($0) == "AXMenu" }) { return menu }
    }
  }
  // Context menus and pop-up lists: reachable from the focused element.
  if let focused = asElement(axAttr(appEl, kAXFocusedUIElementAttribute)) {
    var cur: AXUIElement? = focused
    var top: AXUIElement? = nil
    var hops = 0
    while let c = cur, hops < 12 {
      let role = axRole(c)
      if role == "AXMenu" { top = c }
      if role == "AXWindow" || role == "AXApplication" { break }
      cur = asElement(axAttr(c, kAXParentAttribute))
      hops += 1
    }
    if let t = top { return t }
  }
  // Context menus hang directly off the application element.
  for child in axChildren(appEl) where axRole(child) == "AXMenu" { return child }
  return nil
}

// MARK: - Snapshot traversal

final class Walk {
  var elements: [[String: Any]] = []
  var visited = 0
  var truncated = false
  var texts = 0
  let maxElements: Int
  let maxNodes: Int
  let maxTexts: Int
  let deadline: Date

  init(maxElements: Int, maxNodes: Int, deadlineMs: Int) {
    self.maxElements = maxElements
    self.maxNodes = maxNodes
    self.maxTexts = max(20, maxElements / 2)
    self.deadline = Date().addingTimeInterval(Double(deadlineMs) / 1000.0)
  }

  var exhausted: Bool {
    return elements.count >= maxElements || visited >= maxNodes || Date() > deadline
  }

  func record(_ el: AXUIElement, _ n: Node, kind: String, label: String, path: String) {
    var rec: [String: Any] = ["p": path, "k": kind, "r": n.role, "n": label, "f": frameArr(n.frame), "e": n.enabled]
    switch kind {
    case "field":
      rec["v"] = clean(asString(n.value), max: 160)
    case "combo", "stepper":
      let v = clean(asString(n.value), max: 80)
      if !v.isEmpty { rec["v"] = v }
    case "slider":
      if let num = n.value as? NSNumber { rec["v"] = num.stringValue }
    case "checkbox", "radio", "switch":
      rec["c"] = (n.value as? NSNumber)?.intValue == 1
    case "menuitem":
      if let mark = asString(axAttr(el, "AXMenuItemMarkChar")), !mark.isEmpty { rec["c"] = true }
    default: break
    }
    if let s = n.selected, s, kind == "row" || kind == "tab" || kind == "menu" { rec["s"] = true }
    if let x = n.expanded, kind == "row" || kind == "disclosure" || kind == "combo" { rec["x"] = x }
    if n.focused { rec["fo"] = true }
    elements.append(rec)
  }

  func walk(_ el: AXUIElement, path: String, depth: Int, clip: CGRect?, inTabGroup: Bool, suppressText: Bool) {
    if exhausted { truncated = true; return }
    guard let n = fetch(el) else { return }
    visited += 1

    let hasArea = n.frame.map { $0.width > 0 && $0.height > 0 } ?? false
    if hasArea, n.role != "AXMenu", let c = clip, let f = n.frame, !f.intersects(c) { return }   // scrolled out of view
    if n.role == "AXMenu" && !hasArea { return }                              // closed menu

    let kind = kindOf(n, inTabGroup: inTabGroup)
    var label = ""
    var emitted = false
    var childSuppress = suppressText

    if !kind.isEmpty {
      label = labelOf(el, n, kind: kind)
      switch kind {
      case "text", "heading":
        if !suppressText && hasArea && !label.isEmpty && texts < maxTexts {
          texts += 1
          record(el, n, kind: kind, label: label, path: path)
          emitted = true
        }
      case "image":
        // Only images that do something (or say something) are worth listing.
        if hasArea && !label.isEmpty && !suppressText && axActions(el).contains(kAXPressAction as String) {
          record(el, n, kind: "button", label: label, path: path)
          emitted = true
        }
      case "field", "secure", "combo", "slider", "stepper":
        if hasArea { record(el, n, kind: kind, label: label, path: path); emitted = true }
      default:
        if hasArea && !label.isEmpty { record(el, n, kind: kind, label: label, path: path); emitted = true }
      }
      if emitted && (kind == "row" || kind == "button" || kind == "link" || kind == "menuitem" || kind == "tab"
                     || kind == "checkbox" || kind == "radio" || kind == "switch" || kind == "menu") {
        childSuppress = true   // their caption text is already in the label
      }
    } else if (n.role == "AXGroup" || n.role == "AXUnknown" || n.role == "AXCell" || n.role == "AXLayoutItem")
                && hasArea && !(n.title.isEmpty && n.desc.isEmpty) && n.children.count <= 3 {
      // Custom controls: a labelled container that responds to a press.
      if axActions(el).contains(kAXPressAction as String) {
        label = clean(n.title.isEmpty ? n.desc : n.title)
        record(el, n, kind: "button", label: label, path: path)
        emitted = true
        childSuppress = true
      }
    }

    // Leaves — nothing useful underneath.
    switch kind {
    case "text", "image", "field", "secure", "slider", "stepper", "checkbox", "radio", "switch", "link", "disclosure":
      return
    case "button":
      return
    default: break
    }
    if n.children.isEmpty || depth >= 60 { return }

    var childClip = clip
    if n.role == "AXScrollArea", hasArea, let f = n.frame {
      childClip = clip.map { $0.intersection(f) } ?? f
    } else if n.role == "AXMenu" {
      childClip = nil   // an open pop-up menu extends past the edges of its window
    }
    let childTabs = inTabGroup || n.role == "AXTabGroup"

    // Long tables: jump straight to the rows that are on screen.
    if (n.role == "AXTable" || n.role == "AXOutline") && n.children.count > 40 {
      let visible = asElements(axAttr(el, kAXVisibleRowsAttribute))
      if !visible.isEmpty {
        var indexed = true
        var pairs: [(AXUIElement, Int)] = []
        for row in visible {
          guard let idx = (axAttr(row, kAXIndexAttribute) as? NSNumber)?.intValue, idx >= 0, idx < n.children.count,
                CFEqual(n.children[idx], row) else { indexed = false; break }
          pairs.append((row, idx))
        }
        if indexed {
          for (row, idx) in pairs {
            walk(row, path: path + "." + String(idx), depth: depth + 1, clip: childClip, inTabGroup: childTabs, suppressText: childSuppress)
            if exhausted { truncated = true; return }
          }
          return
        }
      }
    }

    for (i, child) in n.children.enumerated() {
      walk(child, path: path + "." + String(i), depth: depth + 1, clip: childClip, inTabGroup: childTabs, suppressText: childSuppress)
      if exhausted { truncated = true; return }
    }
  }
}

// MARK: - Resolving a path back to a live element

struct Resolved {
  let element: AXUIElement
  let node: Node
  let exact: Bool
}

func rootFor(_ appEl: AXUIElement, tag: String, winTitle: String?, winIndex: Int?) -> AXUIElement? {
  switch tag {
  case "u": return openMenu(appEl)
  case "m": return asElement(axAttr(appEl, kAXMenuBarAttribute))
  default: return pickWindow(appEl, title: winTitle, index: winIndex)?.0
  }
}

func resolve(_ appEl: AXUIElement, path: String, role: String, name: String, winTitle: String?, winIndex: Int?) -> Resolved? {
  let parts = path.split(separator: "/", maxSplits: 1).map(String.init)
  let tag = parts.first ?? "w"
  guard let root = rootFor(appEl, tag: tag, winTitle: winTitle, winIndex: winIndex) else { return nil }
  let indexes = (parts.count > 1 ? parts[1] : "").split(separator: ".").compactMap { Int($0) }

  // 1. Follow the recorded path and check it still lands on the same control.
  var cur: AXUIElement? = root
  var tabs = false
  for idx in indexes {
    guard let c = cur else { break }
    if axRole(c) == "AXTabGroup" { tabs = true }
    let kids = axChildren(c)
    cur = (idx >= 0 && idx < kids.count) ? kids[idx] : nil
  }
  if let c = cur, let n = fetch(c), n.role == role {
    let kind = kindOf(n, inTabGroup: tabs)
    if name.isEmpty || labelOf(c, n, kind: kind) == name { return Resolved(element: c, node: n, exact: true) }
  }

  // 2. The UI shifted — look for the same role + label anywhere under the root.
  if name.isEmpty { return nil }
  let deadline = Date().addingTimeInterval(2.5)
  var queue: [(AXUIElement, Bool)] = [(root, false)]
  var seen = 0
  var loose: Resolved? = nil
  let lname = name.lowercased()
  while !queue.isEmpty && seen < 3000 && Date() < deadline {
    let (el, inTabs) = queue.removeFirst()
    seen += 1
    guard let n = fetch(el) else { continue }
    if n.role == role {
      let label = labelOf(el, n, kind: kindOf(n, inTabGroup: inTabs))
      if label == name { return Resolved(element: el, node: n, exact: false) }
      if loose == nil && label.lowercased() == lname { loose = Resolved(element: el, node: n, exact: false) }
    }
    let childTabs = inTabs || n.role == "AXTabGroup"
    for child in n.children { queue.append((child, childTabs)) }
  }
  return loose
}

// MARK: - Synthetic input (CGEvent)

let eventSource = CGEventSource(stateID: .hidSystemState)

func post(_ ev: CGEvent?, pid: pid_t?) {
  guard let ev = ev else { return }
  if let pid = pid, pid > 0 { ev.postToPid(pid) } else { ev.post(tap: .cghidEventTap) }
}

let keyCodes: [String: CGKeyCode] = [
  "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9, "b": 11, "q": 12, "w": 13,
  "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19, "3": 20, "4": 21, "6": 22, "5": 23, "=": 24, "9": 25,
  "7": 26, "-": 27, "8": 28, "0": 29, "]": 30, "o": 31, "u": 32, "[": 33, "i": 34, "p": 35, "l": 37, "j": 38,
  "'": 39, "k": 40, ";": 41, "\\": 42, ",": 43, "/": 44, "n": 45, "m": 46, ".": 47, "`": 50,
  "return": 36, "enter": 36, "tab": 48, "space": 49, "delete": 51, "backspace": 51, "escape": 53, "esc": 53,
  "forward-delete": 117, "fwd-delete": 117, "home": 115, "end": 119, "page-up": 116, "pageup": 116,
  "page-down": 121, "pagedown": 121, "left": 123, "arrow-left": 123, "right": 124, "arrow-right": 124,
  "down": 125, "arrow-down": 125, "up": 126, "arrow-up": 126,
  "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97, "f7": 98, "f8": 100, "f9": 101, "f10": 109,
  "f11": 103, "f12": 111,
]

func pressKey(_ code: CGKeyCode, flags: CGEventFlags, pid: pid_t?) {
  let down = CGEvent(keyboardEventSource: eventSource, virtualKey: code, keyDown: true)
  down?.flags = flags
  post(down, pid: pid)
  usleep(12_000)
  let up = CGEvent(keyboardEventSource: eventSource, virtualKey: code, keyDown: false)
  up?.flags = flags
  post(up, pid: pid)
  usleep(12_000)
}

/// "cmd+shift+s" → modifier flags + key. Returns false for an unknown key.
func pressCombo(_ combo: String, pid: pid_t?) -> Bool {
  let parts = combo.lowercased().split(separator: "+", omittingEmptySubsequences: false).map { $0.trimmingCharacters(in: .whitespaces) }
  var flags: CGEventFlags = []
  var main = parts.last ?? ""
  if combo.hasSuffix("+") && combo.count > 1 { main = "+" }   // "cmd++"
  for mod in parts.dropLast() {
    switch mod {
    case "cmd", "command", "meta", "super": flags.insert(.maskCommand)
    case "ctrl", "control": flags.insert(.maskControl)
    case "alt", "option", "opt": flags.insert(.maskAlternate)
    case "shift": flags.insert(.maskShift)
    case "fn": flags.insert(.maskSecondaryFn)
    default: break
    }
  }
  if main == "+" { flags.insert(.maskShift); main = "=" }
  if let code = keyCodes[main] {
    pressKey(code, flags: flags, pid: pid)
    return true
  }
  if main.count == 1 {
    // A character with no fixed key code on this layout: send it as text.
    let units = Array(main.utf16)
    let down = CGEvent(keyboardEventSource: eventSource, virtualKey: 0, keyDown: true)
    down?.flags = flags
    down?.keyboardSetUnicodeString(stringLength: units.count, unicodeString: units)
    post(down, pid: pid)
    usleep(12_000)
    let up = CGEvent(keyboardEventSource: eventSource, virtualKey: 0, keyDown: false)
    up?.flags = flags
    up?.keyboardSetUnicodeString(stringLength: units.count, unicodeString: units)
    post(up, pid: pid)
    return true
  }
  return false
}

/// Type text as real key events. Newlines and tabs become Return / Tab presses.
func typeText(_ text: String, pid: pid_t?) {
  var chunk: [UniChar] = []
  func flush() {
    if chunk.isEmpty { return }
    let down = CGEvent(keyboardEventSource: eventSource, virtualKey: 0, keyDown: true)
    down?.flags = []
    down?.keyboardSetUnicodeString(stringLength: chunk.count, unicodeString: chunk)
    post(down, pid: pid)
    usleep(4_000)
    let up = CGEvent(keyboardEventSource: eventSource, virtualKey: 0, keyDown: false)
    up?.flags = []
    up?.keyboardSetUnicodeString(stringLength: chunk.count, unicodeString: chunk)
    post(up, pid: pid)
    usleep(5_000)
    chunk.removeAll(keepingCapacity: true)
  }
  for ch in text {
    if ch == "\n" || ch == "\r\n" || ch == "\r" { flush(); pressKey(36, flags: [], pid: pid); continue }
    if ch == "\t" { flush(); pressKey(48, flags: [], pid: pid); continue }
    // One character per key event: apps that handle keys themselves (rather
    // than through a text field) only look at the first character of an event.
    chunk.append(contentsOf: Array(String(ch).utf16))
    flush()
  }
}

func mouseEvent(_ type: CGEventType, _ p: CGPoint, _ button: CGMouseButton, clicks: Int64 = 1) {
  let ev = CGEvent(mouseEventSource: eventSource, mouseType: type, mouseCursorPosition: p, mouseButton: button)
  ev?.setIntegerValueField(.mouseEventClickState, value: clicks)
  ev?.post(tap: .cghidEventTap)
}

func clickAt(_ p: CGPoint, button: CGMouseButton = .left, count: Int = 1) {
  let down: CGEventType = button == .right ? .rightMouseDown : .leftMouseDown
  let up: CGEventType = button == .right ? .rightMouseUp : .leftMouseUp
  mouseEvent(.mouseMoved, p, button)
  usleep(40_000)
  for i in 1...max(1, count) {
    mouseEvent(down, p, button, clicks: Int64(i))
    usleep(25_000)
    mouseEvent(up, p, button, clicks: Int64(i))
    usleep(45_000)
  }
}

// MARK: - Commands

func requireTrust() {
  if !AXIsProcessTrusted() {
    fail("not_trusted", "Accessibility permission is not granted. Open System Settings → Privacy & Security → Accessibility and enable the app that runs PRE (Terminal, iTerm or node).")
  }
}

func targetApp() -> NSRunningApplication {
  let name = rStr("app")
  guard let app = findApp(name: name, pid: rInt("pid")) else {
    let names = runningApps().compactMap { $0.localizedName }.sorted()
    fail("no_app", name != nil ? "No running app matches \"\(name!)\"." : "No frontmost app.", ["running": names])
  }
  return app
}

func appInfo(_ app: NSRunningApplication) -> [String: Any] {
  return ["name": app.localizedName ?? "", "pid": Int(app.processIdentifier), "bundle": app.bundleIdentifier ?? ""]
}

switch cmd {

case "probe":
  var trusted = AXIsProcessTrusted()
  if !trusted && rBool("prompt", false) {
    let opts = [kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String: true] as CFDictionary
    trusted = AXIsProcessTrustedWithOptions(opts)
  }
  out(["ok": true, "trusted": trusted, "screenCapture": CGPreflightScreenCaptureAccess()])

case "apps":
  requireTrust()
  var list: [[String: Any]] = []
  for app in runningApps() {
    var info = appInfo(app)
    info["active"] = app.isActive
    info["hidden"] = app.isHidden
    let el = AXUIElementCreateApplication(app.processIdentifier)
    AXUIElementSetMessagingTimeout(el, 0.4)
    info["windows"] = Array(asElements(axAttr(el, kAXWindowsAttribute)).prefix(6).map { windowTitle($0) }.filter { !$0.isEmpty })
    list.append(info)
  }
  out(["ok": true, "apps": list, "front": NSWorkspace.shared.frontmostApplication?.localizedName ?? ""])

case "activate":
  requireTrust()
  let app = targetApp()
  let el = appElement(app)
  if app.isHidden { app.unhide() }
  AXUIElementSetAttributeValue(el, kAXFrontmostAttribute as CFString, kCFBooleanTrue)
  if !app.isActive { app.activate(options: [.activateAllWindows]) }
  if let (win, _) = pickWindow(el, title: rStr("window"), index: nil) {
    if asBool(axAttr(win, kAXMinimizedAttribute)) == true {
      AXUIElementSetAttributeValue(win, kAXMinimizedAttribute as CFString, kCFBooleanFalse)
    }
    AXUIElementPerformAction(win, kAXRaiseAction as CFString)
    AXUIElementSetAttributeValue(win, kAXMainAttribute as CFString, kCFBooleanTrue)
  }
  out(["ok": true, "app": appInfo(app)])

case "snapshot":
  requireTrust()
  let started = Date()
  let app = targetApp()
  let el = appElement(app)
  // Electron apps build their accessibility tree only once asked; harmless elsewhere.
  AXUIElementSetAttributeValue(el, "AXManualAccessibility" as CFString, kCFBooleanTrue)
  let walker = Walk(maxElements: rInt("max") ?? 220, maxNodes: rInt("maxNodes") ?? 5000, deadlineMs: rInt("deadlineMs") ?? 3500)
  var response: [String: Any] = ["ok": true, "app": appInfo(app)]

  let wins = asElements(axAttr(el, kAXWindowsAttribute))
  response["windows"] = Array(wins.prefix(12).map { windowTitle($0) })
  if let bar = asElement(axAttr(el, kAXMenuBarAttribute)) {
    response["menus"] = axChildren(bar).compactMap { asString(axAttr($0, kAXTitleAttribute)) }.filter { !$0.isEmpty && $0 != "Apple" }
  }

  if let menu = openMenu(el), let mf = axFrame(menu), mf.width > 0 {
    // A menu is open: describe it instead of the window underneath.
    walker.walk(menu, path: "u/", depth: 0, clip: nil, inTabGroup: false, suppressText: false)
    response["root"] = "menu"
    response["window"] = ["title": "(open menu)", "frame": frameArr(mf)]
  } else if let (win, idx) = pickWindow(el, title: rStr("window"), index: nil) {
    let wf = axFrame(win)
    walker.walk(win, path: "w/", depth: 0, clip: wf, inTabGroup: false, suppressText: false)
    response["root"] = "window"
    response["window"] = ["title": windowTitle(win), "index": idx, "frame": frameArr(wf)]
  } else {
    response["root"] = "none"
  }
  // Paths were built as "<tag>/.0.1" — normalise to "<tag>/0.1".
  response["elements"] = walker.elements.map { rec -> [String: Any] in
    var r = rec
    if let p = r["p"] as? String { r["p"] = p.replacingOccurrences(of: "/.", with: "/") }
    return r
  }
  response["truncated"] = walker.truncated
  response["ms"] = Int(Date().timeIntervalSince(started) * 1000)
  out(response)

case "act":
  requireTrust()
  let app = targetApp()
  let el = appElement(app)
  let action = rStr("action") ?? "press"
  let path = rStr("path") ?? "w/"
  guard let found = resolve(el, path: path, role: rStr("role") ?? "", name: rStr("name") ?? "",
                            winTitle: rStr("window"), winIndex: rInt("windowIndex")) else {
    fail("stale", "That element is no longer on screen. Look again and use the new element numbers.")
  }
  let target = found.element
  let node = found.node
  let frame = frameArr(node.frame)
  let acts = axActions(target)
  var did = ""

  func perform(_ name: String) -> Bool {
    let err = AXUIElementPerformAction(target, name as CFString)
    // cannotComplete after a press usually means the app is busy showing the
    // dialog or sheet the press itself opened.
    return err == .success || err == .cannotComplete
  }

  switch action {
  case "press":
    if !node.enabled { fail("disabled", "That control is disabled.", ["frame": frame]) }
    if acts.contains(kAXPressAction as String), perform(kAXPressAction as String) { did = "press" }
    else if acts.contains(kAXPickAction as String), perform(kAXPickAction as String) { did = "pick" }
    else if acts.contains("AXOpen"), perform("AXOpen") { did = "open" }
    else if node.role == "AXRow" || node.role == "AXCell" {
      if AXUIElementSetAttributeValue(target, kAXSelectedAttribute as CFString, kCFBooleanTrue) == .success { did = "select" }
      else if let parent = asElement(axAttr(target, kAXParentAttribute)),
              AXUIElementSetAttributeValue(parent, kAXSelectedRowsAttribute as CFString, [target] as CFArray) == .success { did = "select" }
    }
    if did.isEmpty { fail("no_action", "This element has no press action — click its position instead.", ["frame": frame]) }

  case "focus":
    if AXUIElementSetAttributeValue(target, kAXFocusedAttribute as CFString, kCFBooleanTrue) == .success { did = "focus" }
    else { fail("no_action", "Could not focus the element — click its position instead.", ["frame": frame]) }

  case "set_value":
    let text = (req["value"] as? String) ?? ((req["value"] as? NSNumber)?.stringValue ?? "")
    var settable: DarwinBoolean = false
    AXUIElementIsAttributeSettable(target, kAXValueAttribute as CFString, &settable)
    if !settable.boolValue { fail("no_action", "This element's value cannot be set directly.", ["frame": frame]) }
    let newValue: CFTypeRef = (node.role == "AXSlider" || node.role == "AXIncrementor")
      ? (NSNumber(value: Double(text) ?? 0) as CFTypeRef) : (text as CFTypeRef)
    if AXUIElementSetAttributeValue(target, kAXValueAttribute as CFString, newValue) != .success {
      fail("no_action", "Setting the value failed.", ["frame": frame])
    }
    did = "set_value"

  case "toggle":
    let current = (node.value as? NSNumber)?.intValue == 1
    let want = (req["value"] as? NSNumber)?.boolValue ?? !current
    if current == want { did = "already" }
    else if acts.contains(kAXPressAction as String), perform(kAXPressAction as String) { did = "press" }
    else { fail("no_action", "This control cannot be toggled directly — click its position instead.", ["frame": frame]) }

  case "show_menu":
    if acts.contains(kAXShowMenuAction as String), perform(kAXShowMenuAction as String) { did = "show_menu" }
    else { fail("no_action", "No context menu action — right-click its position instead.", ["frame": frame]) }

  case "expand", "collapse":
    let want = action == "expand"
    if node.expanded == want { did = "already" }
    else if AXUIElementSetAttributeValue(target, "AXExpanded" as CFString, (want ? kCFBooleanTrue : kCFBooleanFalse)) == .success { did = action }
    else if acts.contains(kAXPressAction as String), perform(kAXPressAction as String) { did = "press" }
    else { fail("no_action", "This element cannot be expanded directly.", ["frame": frame]) }

  case "scroll_to":
    if acts.contains("AXScrollToVisible"), perform("AXScrollToVisible") { did = "scroll_to" }
    else { fail("no_action", "This element cannot be scrolled into view directly.", ["frame": frame]) }

  case "info":
    did = "info"

  default:
    fail("bad_request", "Unknown act action \"\(action)\".")
  }

  var response: [String: Any] = ["ok": true, "did": did, "frame": frame, "exact": found.exact]
  if action != "press" {
    usleep(60_000)
    if node.role != "AXTextField" || node.subrole != "AXSecureTextField" {
      if let v = asString(axAttr(target, kAXValueAttribute)) { response["value"] = clean(v, max: rInt("maxValue") ?? 400) }
    }
    if let f = asBool(axAttr(target, kAXFocusedAttribute)) { response["focused"] = f }
  }
  out(response)

case "menu":
  requireTrust()
  let app = targetApp()
  let el = appElement(app)
  guard let bar = asElement(axAttr(el, kAXMenuBarAttribute)) else { fail("no_menu", "\(app.localizedName ?? "This app") has no menu bar.") }
  let path = (req["path"] as? [String]) ?? []
  func norm(_ s: String) -> String {
    return s.lowercased().replacingOccurrences(of: "…", with: "").replacingOccurrences(of: "...", with: "")
      .trimmingCharacters(in: .whitespaces)
  }
  func titles(_ items: [AXUIElement]) -> [String] {
    return items.compactMap { item -> String? in
      let t = asString(axAttr(item, kAXTitleAttribute)) ?? ""
      if t.isEmpty { return nil }
      return asBool(axAttr(item, kAXEnabledAttribute)) == false ? t + " (disabled)" : t
    }
  }
  func match(_ items: [AXUIElement], _ wanted: String) -> AXUIElement? {
    let w = norm(wanted)
    if let exact = items.first(where: { norm(asString(axAttr($0, kAXTitleAttribute)) ?? "") == w }) { return exact }
    return items.first(where: { let t = norm(asString(axAttr($0, kAXTitleAttribute)) ?? ""); return !t.isEmpty && t.hasPrefix(w) })
  }
  var level = axChildren(bar).filter { (asString(axAttr($0, kAXTitleAttribute)) ?? "") != "Apple" || path.first == "Apple" }
  if path.isEmpty { out(["ok": true, "menus": titles(level)]) }
  var current: AXUIElement? = nil
  for (i, segment) in path.enumerated() {
    guard let item = match(level, segment) else {
      fail("no_item", "No menu item \"\(segment)\"" + (i > 0 ? " in \(path[..<i].joined(separator: " > "))." : " in the menu bar."),
           ["available": Array(titles(level).prefix(60)), "at": Array(path[..<i])])
    }
    current = item
    if i < path.count - 1 {
      guard let sub = axChildren(item).first(where: { axRole($0) == "AXMenu" }) else {
        fail("no_item", "\"\(segment)\" has no submenu.", ["at": Array(path[...i])])
      }
      level = axChildren(sub)
    }
  }
  guard let item = current else { fail("bad_request", "Empty menu path.") }
  if let sub = axChildren(item).first(where: { axRole($0) == "AXMenu" }), !axChildren(sub).isEmpty, rBool("list", false) || path.count == 1 {
    // A bare top-level name (or list:true) lists the menu instead of opening it.
    out(["ok": true, "did": "list", "items": Array(titles(axChildren(sub)).prefix(80)), "at": path])
  }
  if asBool(axAttr(item, kAXEnabledAttribute)) == false {
    fail("disabled", "The menu item \"\(path.joined(separator: " > "))\" is disabled right now.")
  }
  let err = AXUIElementPerformAction(item, kAXPressAction as CFString)
  if err != .success && err != .cannotComplete { fail("no_action", "The menu item could not be chosen (AX error \(err.rawValue)).") }
  out(["ok": true, "did": "press", "item": asString(axAttr(item, kAXTitleAttribute)) ?? ""])

case "fill":
  // Focus a text control, optionally clear it, type into it like a person
  // would, and read the result back. Falls back to setting the value directly
  // when the keystrokes had no effect.
  requireTrust()
  let app = targetApp()
  let el = appElement(app)
  let text = (req["text"] as? String) ?? ""
  guard let found = resolve(el, path: rStr("path") ?? "w/", role: rStr("role") ?? "", name: rStr("name") ?? "",
                            winTitle: rStr("window"), winIndex: rInt("windowIndex")) else {
    fail("stale", "That element is no longer on screen. Look again and use the new element numbers.")
  }
  let target = found.element
  let node = found.node
  let frame = frameArr(node.frame)
  if !node.enabled { fail("disabled", "That field is disabled.", ["frame": frame]) }
  let secure = node.subrole == "AXSecureTextField"
  let pid = app.processIdentifier
  func currentValue() -> String { return asString(axAttr(target, kAXValueAttribute)) ?? "" }

  let focusedOK = AXUIElementSetAttributeValue(target, kAXFocusedAttribute as CFString, kCFBooleanTrue) == .success
  if !focusedOK && asBool(axAttr(target, kAXFocusedAttribute)) != true {
    fail("no_action", "Could not focus the field — click its position, then type.", ["frame": frame])
  }
  usleep(80_000)
  var settable: DarwinBoolean = false
  AXUIElementIsAttributeSettable(target, kAXValueAttribute as CFString, &settable)

  if rBool("clear", true) && !currentValue().isEmpty {
    if !(settable.boolValue && AXUIElementSetAttributeValue(target, kAXValueAttribute as CFString, "" as CFTypeRef) == .success) {
      _ = pressCombo("cmd+a", pid: pid)
      usleep(40_000)
      pressKey(51, flags: [], pid: pid)
    }
    usleep(60_000)
  }
  let before = secure ? "" : currentValue()
  var did = "typed"
  typeText(text, pid: pid)
  usleep(120_000)
  if !secure && !text.isEmpty && currentValue() == before && settable.boolValue {
    // Keystrokes never arrived (some apps ignore synthetic keys) — set it directly.
    if AXUIElementSetAttributeValue(target, kAXValueAttribute as CFString, (before + text) as CFTypeRef) == .success { did = "set_value" }
  }
  var response: [String: Any] = ["ok": true, "did": did, "frame": frame, "exact": found.exact]
  if !secure { response["value"] = clean(currentValue(), max: 400) }
  if rBool("submit", false) {
    usleep(60_000)
    pressKey(36, flags: [], pid: pid)
    response["submitted"] = true
  }
  out(response)

case "type":
  requireTrust()
  let text = (req["text"] as? String) ?? ""
  let pid: pid_t? = rInt("pid").map { pid_t($0) }
  if rBool("clear", false) {
    _ = pressCombo("cmd+a", pid: pid)
    usleep(40_000)
    pressKey(51, flags: [], pid: pid)
    usleep(40_000)
  }
  typeText(text, pid: pid)
  if rBool("submit", false) {
    usleep(60_000)
    pressKey(36, flags: [], pid: pid)
  }
  out(["ok": true, "typed": text.count])

case "key":
  requireTrust()
  let key = (req["key"] as? String) ?? ""
  let pid: pid_t? = rInt("pid").map { pid_t($0) }
  if key.isEmpty { fail("bad_request", "key required") }
  if !pressCombo(key, pid: pid) { fail("bad_key", "Unknown key \"\(key)\".") }
  out(["ok": true, "key": key])

case "mouse":
  let op = rStr("op") ?? "click"
  if op == "cursor" {
    let loc = CGEvent(source: nil)?.location ?? .zero
    out(["ok": true, "x": Int(loc.x), "y": Int(loc.y)])
  }
  requireTrust()
  let p = CGPoint(x: rDouble("x") ?? 0, y: rDouble("y") ?? 0)
  switch op {
  case "click": clickAt(p)
  case "double": clickAt(p, count: 2)
  case "right": clickAt(p, button: .right)
  case "move": mouseEvent(.mouseMoved, p, .left)
  case "drag":
    let to = CGPoint(x: rDouble("toX") ?? p.x, y: rDouble("toY") ?? p.y)
    mouseEvent(.mouseMoved, p, .left)
    usleep(40_000)
    mouseEvent(.leftMouseDown, p, .left)
    usleep(60_000)
    let steps = 12
    for i in 1...steps {
      let t = CGFloat(i) / CGFloat(steps)
      mouseEvent(.leftMouseDragged, CGPoint(x: p.x + (to.x - p.x) * t, y: p.y + (to.y - p.y) * t), .left)
      usleep(14_000)
    }
    usleep(40_000)
    mouseEvent(.leftMouseUp, to, .left)
  case "scroll":
    if req["x"] != nil && req["y"] != nil {
      mouseEvent(.mouseMoved, p, .left)
      usleep(40_000)
    }
    let lines = Int32(rInt("lines") ?? 3)
    let dy = (rStr("direction") ?? "down") == "up" ? lines : -lines
    let dx = Int32(rInt("dx") ?? 0)
    let ev = CGEvent(scrollWheelEvent2Source: eventSource, units: .line, wheelCount: 2, wheel1: dy, wheel2: dx, wheel3: 0)
    ev?.post(tap: .cghidEventTap)
  default:
    fail("bad_request", "Unknown mouse op \"\(op)\".")
  }
  out(["ok": true, "op": op])

default:
  fail("bad_request", "Unknown command \"\(cmd)\".")
}
