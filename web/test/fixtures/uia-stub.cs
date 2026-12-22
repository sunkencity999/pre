// Minimal stand-in for System.Windows.Automation, so pre-uia.ps1 can be
// exercised on machines without Windows UI Automation (CI on macOS/Linux).
// It models a small fake desktop: a Notepad-like window with a menu bar, an
// editor, a button, a checkbox, a password box, a list and an owned dialog.
using System;
using System.Collections.Generic;

namespace System.Windows {
  public struct Rect {
    public double X, Y, Width, Height;
    public bool IsEmpty { get { return Width < 0; } }
    public Rect(double x, double y, double w, double h) { X = x; Y = y; Width = w; Height = h; }
    public static Rect Empty { get { return new Rect(0, 0, -1, -1); } }
  }
}

namespace System.Windows.Automation {
  public class AutomationProperty { public string Name; public AutomationProperty(string n) { Name = n; } }
  public class AutomationPattern { public string Name; public AutomationPattern(string n) { Name = n; } }

  public class ControlType {
    public string ProgrammaticName;
    public ControlType(string n) { ProgrammaticName = "ControlType." + n; }
    public static readonly ControlType Window = new ControlType("Window");
    public static readonly ControlType Pane = new ControlType("Pane");
    public static readonly ControlType TitleBar = new ControlType("TitleBar");
    public static readonly ControlType MenuBar = new ControlType("MenuBar");
    public static readonly ControlType Menu = new ControlType("Menu");
    public static readonly ControlType MenuItem = new ControlType("MenuItem");
    public static readonly ControlType Button = new ControlType("Button");
    public static readonly ControlType Edit = new ControlType("Edit");
    public static readonly ControlType Document = new ControlType("Document");
    public static readonly ControlType CheckBox = new ControlType("CheckBox");
    public static readonly ControlType Text = new ControlType("Text");
    public static readonly ControlType List = new ControlType("List");
    public static readonly ControlType ListItem = new ControlType("ListItem");
    public static readonly ControlType ComboBox = new ControlType("ComboBox");
  }

  public enum TreeScope { Element = 1, Children = 2, Descendants = 4, Subtree = 7 }
  public enum ToggleState { Off, On, Indeterminate }
  public enum ExpandCollapseState { Collapsed, Expanded, PartiallyExpanded, LeafNode }

  public class Condition { }
  public class PropertyCondition : Condition {
    public AutomationProperty Property; public object Value;
    public PropertyCondition(AutomationProperty p, object v) { Property = p; Value = v; }
  }
  public class AndCondition : Condition {
    public Condition[] Conditions;
    public AndCondition(params Condition[] c) { Conditions = c; }
  }

  public class CacheRequest {
    public void Add(AutomationProperty p) { }
    public void Add(AutomationPattern p) { }
  }

  public struct AutomationElementInformation {
    public string Name; public ControlType ControlType; public bool IsEnabled; public bool IsOffscreen;
    public System.Windows.Rect BoundingRectangle; public bool HasKeyboardFocus; public bool IsPassword;
    public string AutomationId; public string ClassName; public string HelpText; public int ProcessId;
    public AutomationElement LabeledBy;
  }

  public struct ValueInfo { public string Value; public bool IsReadOnly; }
  public class ValuePattern {
    public static readonly AutomationPattern Pattern = new AutomationPattern("Value");
    AutomationElement owner;
    public ValuePattern(AutomationElement o) { owner = o; }
    public ValueInfo Current { get { return new ValueInfo { Value = owner.Value, IsReadOnly = owner.ReadOnly }; } }
    public void SetValue(string v) { owner.Value = v; }
  }
  public struct RangeInfo { public double Value; }
  public class RangeValuePattern {
    public static readonly AutomationPattern Pattern = new AutomationPattern("RangeValue");
    public RangeInfo Current { get { return new RangeInfo(); } }
    public void SetValue(double v) { }
  }
  public struct ToggleInfo { public ToggleState ToggleState; }
  public class TogglePattern {
    public static readonly AutomationPattern Pattern = new AutomationPattern("Toggle");
    AutomationElement owner;
    public TogglePattern(AutomationElement o) { owner = o; }
    public ToggleInfo Current { get { return new ToggleInfo { ToggleState = owner.Checked ? ToggleState.On : ToggleState.Off }; } }
    public void Toggle() { owner.Checked = !owner.Checked; }
  }
  public struct SelectionItemInfo { public bool IsSelected; }
  public class SelectionItemPattern {
    public static readonly AutomationPattern Pattern = new AutomationPattern("SelectionItem");
    AutomationElement owner;
    public SelectionItemPattern(AutomationElement o) { owner = o; }
    public SelectionItemInfo Current { get { return new SelectionItemInfo { IsSelected = owner.Selected }; } }
    public void Select() { owner.Selected = true; }
  }
  public struct ExpandCollapseInfo { public ExpandCollapseState ExpandCollapseState; }
  public class ExpandCollapsePattern {
    public static readonly AutomationPattern Pattern = new AutomationPattern("ExpandCollapse");
    AutomationElement owner;
    public ExpandCollapsePattern(AutomationElement o) { owner = o; }
    public ExpandCollapseInfo Current { get { return new ExpandCollapseInfo { ExpandCollapseState = owner.Expanded ? ExpandCollapseState.Expanded : ExpandCollapseState.Collapsed }; } }
    public void Expand() { owner.Expanded = true; foreach (var k in owner.Kids) k.Offscreen = false; }
    public void Collapse() { owner.Expanded = false; foreach (var k in owner.Kids) k.Offscreen = true; }
  }
  public class InvokePattern {
    public static readonly AutomationPattern Pattern = new AutomationPattern("Invoke");
    public void Invoke() { }
  }
  public class ScrollItemPattern {
    public static readonly AutomationPattern Pattern = new AutomationPattern("ScrollItem");
    public void ScrollIntoView() { }
  }

  public class AutomationElement {
    public static readonly AutomationProperty NameProperty = new AutomationProperty("Name");
    public static readonly AutomationProperty ControlTypeProperty = new AutomationProperty("ControlType");
    public static readonly AutomationProperty IsEnabledProperty = new AutomationProperty("IsEnabled");
    public static readonly AutomationProperty IsOffscreenProperty = new AutomationProperty("IsOffscreen");
    public static readonly AutomationProperty BoundingRectangleProperty = new AutomationProperty("BoundingRectangle");
    public static readonly AutomationProperty HasKeyboardFocusProperty = new AutomationProperty("HasKeyboardFocus");
    public static readonly AutomationProperty IsPasswordProperty = new AutomationProperty("IsPassword");
    public static readonly AutomationProperty AutomationIdProperty = new AutomationProperty("AutomationId");
    public static readonly AutomationProperty ClassNameProperty = new AutomationProperty("ClassName");
    public static readonly AutomationProperty HelpTextProperty = new AutomationProperty("HelpText");
    public static readonly AutomationProperty ProcessIdProperty = new AutomationProperty("ProcessId");

    public string Name = ""; public ControlType Type; public bool Enabled = true; public bool Offscreen;
    public System.Windows.Rect Rect = System.Windows.Rect.Empty; public bool Focused; public bool Password;
    public string Id = ""; public string Class = ""; public string Help = ""; public int Pid;
    public string Value; public bool ReadOnly; public bool Checked; public bool Selected; public bool Expanded;
    public HashSet<string> Patterns = new HashSet<string>();
    public List<AutomationElement> Kids = new List<AutomationElement>();
    public AutomationElement Parent; public AutomationElement Label;

    AutomationElementInformation Info() {
      return new AutomationElementInformation {
        Name = Name, ControlType = Type, IsEnabled = Enabled, IsOffscreen = Offscreen, BoundingRectangle = Rect,
        HasKeyboardFocus = Focused, IsPassword = Password, AutomationId = Id, ClassName = Class, HelpText = Help,
        ProcessId = Pid, LabeledBy = Label };
    }
    public AutomationElementInformation Cached { get { return Info(); } }
    public AutomationElementInformation Current { get { return Info(); } }

    public bool TryGetCurrentPattern(AutomationPattern pattern, out object patternObject) {
      patternObject = null;
      if (!Patterns.Contains(pattern.Name)) return false;
      switch (pattern.Name) {
        case "Value": patternObject = new ValuePattern(this); break;
        case "RangeValue": patternObject = new RangeValuePattern(); break;
        case "Toggle": patternObject = new TogglePattern(this); break;
        case "SelectionItem": patternObject = new SelectionItemPattern(this); break;
        case "ExpandCollapse": patternObject = new ExpandCollapsePattern(this); break;
        case "Invoke": patternObject = new InvokePattern(); break;
        case "ScrollItem": patternObject = new ScrollItemPattern(); break;
      }
      return patternObject != null;
    }
    public void SetFocus() { Focused = true; }

    static bool Matches(AutomationElement el, Condition c) {
      var and = c as AndCondition;
      if (and != null) { foreach (var sub in and.Conditions) if (!Matches(el, sub)) return false; return true; }
      var pc = c as PropertyCondition;
      if (pc == null) return true;
      switch (pc.Property.Name) {
        case "Name": return el.Name == (string)pc.Value;
        case "ControlType": return el.Type == (ControlType)pc.Value;
        case "ProcessId": return el.Pid == Convert.ToInt32(pc.Value);
      }
      return false;
    }
    void Collect(TreeScope scope, Condition c, List<AutomationElement> into, bool top) {
      foreach (var k in Kids) {
        if (Matches(k, c)) into.Add(k);
        if (scope == TreeScope.Descendants || scope == TreeScope.Subtree) k.Collect(scope, c, into, false);
      }
    }
    public List<AutomationElement> FindAll(TreeScope scope, Condition c) {
      var list = new List<AutomationElement>(); Collect(scope, c, list, true); return list;
    }
    public AutomationElement FindFirst(TreeScope scope, Condition c) {
      var list = FindAll(scope, c); return list.Count > 0 ? list[0] : null;
    }

    public AutomationElement Add(AutomationElement kid) { kid.Parent = this; if (kid.Pid == 0) kid.Pid = Pid; Kids.Add(kid); return kid; }

    static AutomationElement root;
    static AutomationElement focused;
    public static AutomationElement RootElement { get { if (root == null) Build(); return root; } }
    public static AutomationElement FocusedElement { get { if (root == null) Build(); return focused; } }

    static AutomationElement El(string name, ControlType type, double x, double y, double w, double h, params string[] patterns) {
      var e = new AutomationElement { Name = name, Type = type, Rect = new System.Windows.Rect(x, y, w, h) };
      foreach (var p in patterns) e.Patterns.Add(p);
      return e;
    }

    static void Build() {
      root = new AutomationElement { Name = "Desktop", Type = ControlType.Pane, Rect = new System.Windows.Rect(0, 0, 1920, 1080) };
      bool dialog = Environment.GetEnvironmentVariable("UIA_STUB_DIALOG") == "1";

      var taskbar = root.Add(El("Taskbar", ControlType.Pane, 0, 1040, 1920, 40));
      taskbar.Class = "Shell_TrayWnd"; taskbar.Pid = 4;

      var np = root.Add(El("Untitled - Notepad", ControlType.Window, 100, 100, 800, 600));
      np.Class = "Notepad"; np.Pid = Diagnostics.Process.GetCurrentProcess().Id;
      np.Add(El("Untitled - Notepad", ControlType.TitleBar, 100, 100, 800, 30)).Add(El("Close", ControlType.Button, 860, 100, 40, 30, "Invoke"));
      var bar = np.Add(El("Application", ControlType.MenuBar, 100, 130, 800, 20));
      var file = bar.Add(El("File", ControlType.MenuItem, 100, 130, 40, 20, "ExpandCollapse"));
      foreach (var n in new[] { "New\tCtrl+N", "Save As\u2026", "Exit" }) {
        var mi = file.Add(El(n, ControlType.MenuItem, 100, 150, 160, 22, "Invoke")); mi.Offscreen = true;
      }
      var disabled = file.Add(El("Print", ControlType.MenuItem, 100, 216, 160, 22, "Invoke")); disabled.Offscreen = true; disabled.Enabled = false;
      bar.Add(El("Edit", ControlType.MenuItem, 140, 130, 40, 20, "ExpandCollapse"));

      var doc = np.Add(El("Text editor", ControlType.Document, 100, 150, 800, 400, "Value")); doc.Value = "hello"; doc.Focused = true;
      np.Add(El("Save", ControlType.Button, 110, 560, 80, 24, "Invoke"));
      np.Add(El("Word wrap", ControlType.CheckBox, 200, 560, 100, 24, "Toggle"));
      var caption = np.Add(El("Password:", ControlType.Text, 310, 560, 70, 24));
      var pw = np.Add(El("", ControlType.Edit, 380, 560, 120, 24, "Value")); pw.Password = true; pw.Value = "hunter2"; pw.Label = caption;
      np.Add(El("Ln 1, Col 1 \u2014 caf\u00e9 \ud83d\ude00", ControlType.Text, 100, 680, 300, 20));
      var list = np.Add(El("Recent", ControlType.List, 520, 560, 200, 100));
      list.Add(El("alpha", ControlType.ListItem, 520, 560, 200, 20, "SelectionItem")).Selected = true;
      list.Add(El("beta", ControlType.ListItem, 520, 580, 200, 20, "SelectionItem"));
      var hidden = list.Add(El("offscreen-item", ControlType.ListItem, 520, 2000, 200, 20, "SelectionItem")); hidden.Offscreen = true;
      np.Add(El("Disabled thing", ControlType.Button, 740, 560, 100, 24, "Invoke")).Enabled = false;
      np.Add(El("No pattern", ControlType.Button, 740, 590, 100, 24));
      if (dialog) {
        var dlg = np.Add(El("Save As", ControlType.Window, 200, 200, 500, 300));
        dlg.Add(El("File name:", ControlType.Edit, 220, 240, 300, 24, "Value")).Value = "Untitled.txt";
        dlg.Add(El("Save", ControlType.Button, 540, 440, 70, 24, "Invoke"));
        dlg.Add(El("Cancel", ControlType.Button, 620, 440, 70, 24, "Invoke"));
      }

      var calc = root.Add(El("Calculator", ControlType.Window, 1000, 100, 320, 500));
      calc.Class = "ApplicationFrameWindow"; calc.Pid = 1;
      calc.Add(El("Seven", ControlType.Button, 1010, 300, 60, 40, "Invoke"));

      focused = doc;
    }
  }

  public class TreeWalker {
    public static readonly TreeWalker ControlViewWalker = new TreeWalker();
    public AutomationElement GetFirstChild(AutomationElement el) { return el.Kids.Count > 0 ? el.Kids[0] : null; }
    public AutomationElement GetFirstChild(AutomationElement el, CacheRequest c) { return GetFirstChild(el); }
    public AutomationElement GetNextSibling(AutomationElement el) {
      if (el.Parent == null) return null;
      int i = el.Parent.Kids.IndexOf(el);
      return i + 1 < el.Parent.Kids.Count ? el.Parent.Kids[i + 1] : null;
    }
    public AutomationElement GetNextSibling(AutomationElement el, CacheRequest c) { return GetNextSibling(el); }
    public AutomationElement GetParent(AutomationElement el) { return el.Parent; }
  }

  public static class Automation {
    public static bool Compare(AutomationElement a, AutomationElement b) { return ReferenceEquals(a, b); }
  }
}
