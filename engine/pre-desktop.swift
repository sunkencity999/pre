// PRE Desktop — Native macOS desktop app for PRE (Personal Reasoning Engine)
// Wraps the web GUI (localhost:7749) in a WKWebView with dock icon and native window.
// Starts the PRE server automatically if not already running (through
// web/pre-server.sh, which knows the model backend PRE is set up with).
// The Dock menu and File > Terminal Chat open the terminal chat.
// Compile: swiftc -O -o "PRE Desktop.app/Contents/MacOS/pre-desktop" pre-desktop.swift -framework Cocoa -framework WebKit

import Cocoa
import WebKit

// ── Configuration ──────────────────────────────────────────────────────────

let WEB_PORT = ProcessInfo.processInfo.environment["PRE_WEB_PORT"] ?? "7749"
let PRE_URL = "http://localhost:\(WEB_PORT)"

// Launch URL carries the install token in the fragment (#token=...) so the
// embedded web GUI authenticates when PRE_REQUIRE_AUTH=1. The fragment never
// reaches the server and is scrubbed by the SPA. Harmless when auth is off.
func preLaunchURL() -> String {
    let tokenPath = (NSHomeDirectory() as NSString).appendingPathComponent(".pre/auth-token")
    if let token = try? String(contentsOfFile: tokenPath, encoding: .utf8) {
        let trimmed = token.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty { return "\(PRE_URL)/#token=\(trimmed)" }
    }
    return PRE_URL
}

// Where PRE is installed. The app is copied to ~/Applications, so it cannot
// find PRE from its own location: the installer writes the folder into the app
// (Contents/Resources/pre-home). PRE_HOME overrides it; run from the source
// tree (engine/PRE Desktop.app), the folder is two levels above the app.
func resolvePreHome() -> String {
    let fm = FileManager.default
    func isHome(_ p: String) -> Bool { return !p.isEmpty && fm.fileExists(atPath: p + "/web/server.js") }
    if let env = ProcessInfo.processInfo.environment["PRE_HOME"], isHome(env) { return env }
    if let res = Bundle.main.resourcePath,
       let text = try? String(contentsOfFile: res + "/pre-home", encoding: .utf8) {
        let p = text.trimmingCharacters(in: .whitespacesAndNewlines)
        if isHome(p) { return p }
    }
    // <home>/engine/PRE Desktop.app/Contents/MacOS/pre-desktop
    var url = URL(fileURLWithPath: CommandLine.arguments[0]).resolvingSymlinksInPath()
    for _ in 0..<5 { url = url.deletingLastPathComponent() }
    return url.path
}

let preHome = resolvePreHome()
let webDir = preHome + "/web"
let preServerScript = webDir + "/pre-server.sh"
let terminalScript = preHome + "/PRE Terminal.command"
let homeDir = FileManager.default.homeDirectoryForCurrentUser.path
let preDir = homeDir + "/.pre"

// ── Server Manager ─────────────────────────────────────────────────────────

class ServerManager {
    var serverStartedByUs = false

    func isServerRunning(completion: @escaping (Bool) -> Void) {
        checkHTTP(url: "\(PRE_URL)/api/health", completion: completion)
    }

    func ensureServer(onProgress: @escaping (String) -> Void, completion: @escaping (Bool) -> Void) {
        isServerRunning { [self] running in
            if running {
                DispatchQueue.main.async { completion(true) }
                return
            }

            DispatchQueue.global(qos: .userInitiated).async { [self] in
                // pre-server.sh starts what the chosen model backend needs (Ollama
                // for PRE's own model, nothing extra for LM Studio or an endpoint)
                // and then the server itself.
                DispatchQueue.main.async { onProgress("Starting PRE server...") }
                guard FileManager.default.fileExists(atPath: preServerScript) else {
                    DispatchQueue.main.async {
                        onProgress("PRE was not found at \(preHome). Run PRE's installer again.")
                        completion(false)
                    }
                    return
                }
                self.serverStartedByUs = true
                // An app opened from the Dock gets a short PATH: add the usual homes of Node.js and Ollama
                let path = "/opt/homebrew/bin:/usr/local/bin:\(homeDir)/.local/bin:$PATH"
                let log = "\(preDir)/logs/launcher-server.log"
                self.runShell("mkdir -p '\(preDir)/logs'; cd '\(webDir)' && PATH=\"\(path)\" nohup bash '\(preServerScript)' >> '\(log)' 2>&1 &")

                // Wait up to 90s for the server to answer (a first start may load the model)
                DispatchQueue.main.async { onProgress("Waiting for PRE to answer...") }
                var serverOk = false
                for _ in 0..<90 {
                    Thread.sleep(forTimeInterval: 1)
                    let sem = DispatchSemaphore(value: 0)
                    self.isServerRunning { ok in serverOk = ok; sem.signal() }
                    sem.wait()
                    if serverOk { break }
                }

                DispatchQueue.main.async {
                    completion(serverOk)
                }
            }
        }
    }

    func stopServer() {
        runShell("lsof -ti :\(WEB_PORT) -sTCP:LISTEN | xargs kill 2>/dev/null")
    }

    private func checkHTTP(url: String, completion: @escaping (Bool) -> Void) {
        guard let reqURL = URL(string: url) else {
            completion(false)
            return
        }
        var request = URLRequest(url: reqURL)
        request.timeoutInterval = 3
        request.httpMethod = "GET"
        URLSession.shared.dataTask(with: request) { _, response, error in
            if let http = response as? HTTPURLResponse, error == nil {
                completion((200...399).contains(http.statusCode))
            } else {
                completion(false)
            }
        }.resume()
    }

    @discardableResult
    func runShell(_ command: String) -> String {
        let task = Process()
        let pipe = Pipe()
        task.standardOutput = pipe
        task.standardError = pipe
        task.executableURL = URL(fileURLWithPath: "/bin/zsh")
        task.arguments = ["-c", command]
        task.environment = ProcessInfo.processInfo.environment
        do {
            try task.run()
            task.waitUntilExit()
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            return String(data: data, encoding: .utf8) ?? ""
        } catch {
            return ""
        }
    }
}

// ── Loading View ───────────────────────────────────────────────────────────

class LoadingView: NSView {
    private let statusLabel = NSTextField(labelWithString: "Starting PRE...")
    private let titleLabel = NSTextField(labelWithString: "PRE")

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        setup()
    }

    required init?(coder: NSCoder) {
        super.init(coder: coder)
        setup()
    }

    private func setup() {
        wantsLayer = true
        layer?.backgroundColor = NSColor(red: 0.039, green: 0.039, blue: 0.039, alpha: 1.0).cgColor

        // Title
        titleLabel.font = NSFont.systemFont(ofSize: 48, weight: .bold)
        titleLabel.textColor = NSColor(red: 0.424, green: 0.706, blue: 0.933, alpha: 1.0) // #6cb4ee
        titleLabel.alignment = .center
        titleLabel.translatesAutoresizingMaskIntoConstraints = false
        addSubview(titleLabel)

        // Status
        statusLabel.font = NSFont.systemFont(ofSize: 14, weight: .regular)
        statusLabel.textColor = NSColor(white: 0.5, alpha: 1.0)
        statusLabel.alignment = .center
        statusLabel.translatesAutoresizingMaskIntoConstraints = false
        addSubview(statusLabel)

        NSLayoutConstraint.activate([
            titleLabel.centerXAnchor.constraint(equalTo: centerXAnchor),
            titleLabel.centerYAnchor.constraint(equalTo: centerYAnchor, constant: -20),
            statusLabel.centerXAnchor.constraint(equalTo: centerXAnchor),
            statusLabel.topAnchor.constraint(equalTo: titleLabel.bottomAnchor, constant: 12),
        ])
    }

    func setStatus(_ text: String) {
        statusLabel.stringValue = text
    }
}

// ── App Delegate ───────────────────────────────────────────────────────────

class PreDesktopApp: NSObject, NSApplicationDelegate, WKNavigationDelegate, WKUIDelegate {
    var window: NSWindow!
    var webView: WKWebView!
    var loadingView: LoadingView!
    let serverManager = ServerManager()
    var healthTimer: Timer?

    func applicationDidFinishLaunching(_ notification: Notification) {
        setupMenuBar()
        createWindow()
        startLoading()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        return true
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        healthTimer?.invalidate()

        if !serverManager.serverStartedByUs {
            return .terminateNow
        }

        // If LaunchAgent is loaded, it will manage the server — just quit
        let plistPath = homeDir + "/Library/LaunchAgents/com.pre.server.plist"
        if FileManager.default.fileExists(atPath: plistPath) {
            return .terminateNow
        }

        // We started the server and there's no LaunchAgent — ask the user
        let alert = NSAlert()
        alert.messageText = "Quit PRE"
        alert.informativeText = "The PRE server is still running. Do you want to stop it?"
        alert.addButton(withTitle: "Quit & Stop Server")
        alert.addButton(withTitle: "Quit (Keep Running)")
        alert.addButton(withTitle: "Cancel")

        let response = alert.runModal()
        switch response {
        case .alertFirstButtonReturn:
            serverManager.stopServer()
            return .terminateNow
        case .alertSecondButtonReturn:
            return .terminateNow
        default:
            return .terminateCancel
        }
    }

    // ── Window ─────────────────────────────────────────────────────────────

    func createWindow() {
        window = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1280, height: 820),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        window.title = "PRE"
        window.titlebarAppearsTransparent = true
        window.backgroundColor = NSColor(red: 0.039, green: 0.039, blue: 0.039, alpha: 1.0)
        window.setFrameAutosaveName("PREDesktopMainWindow")
        window.minSize = NSSize(width: 800, height: 500)
        window.center()

        // Loading view (shown until server is ready)
        loadingView = LoadingView(frame: window.contentView!.bounds)
        loadingView.autoresizingMask = [.width, .height]
        window.contentView?.addSubview(loadingView)

        // WebView (hidden until loaded)
        let config = WKWebViewConfiguration()
        config.preferences.setValue(true, forKey: "developerExtrasEnabled")
        config.defaultWebpagePreferences.allowsContentJavaScript = true
        config.websiteDataStore = .default()

        webView = WKWebView(frame: window.contentView!.bounds, configuration: config)
        webView.autoresizingMask = [.width, .height]
        webView.navigationDelegate = self
        webView.uiDelegate = self
        webView.allowsMagnification = true
        webView.allowsBackForwardNavigationGestures = false
        webView.isHidden = true
        webView.customUserAgent = "PRE-Desktop/2.0"
        // Match dark theme background to avoid white flash
        webView.setValue(false, forKey: "drawsBackground")
        window.contentView?.addSubview(webView)

        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    // ── Server Startup + Load ──────────────────────────────────────────────

    func startLoading() {
        loadingView.setStatus("Connecting to server...")

        serverManager.ensureServer(
            onProgress: { [weak self] status in
                self?.loadingView.setStatus(status)
            },
            completion: { [weak self] ok in
                guard let self = self else { return }
                if ok {
                    self.loadPage()
                } else {
                    self.loadingView.setStatus("PRE's server did not start. See ~/.pre/logs/launcher-server.log")
                }
            }
        )
    }

    func loadPage() {
        guard let url = URL(string: preLaunchURL()) else { return }
        webView.load(URLRequest(url: url))

        // Start health monitoring
        healthTimer = Timer.scheduledTimer(withTimeInterval: 10, repeats: true) { [weak self] _ in
            self?.serverManager.isServerRunning { ok in
                DispatchQueue.main.async {
                    if !ok {
                        self?.window.title = "PRE (reconnecting...)"
                    } else {
                        self?.window.title = "PRE"
                    }
                }
            }
        }
    }

    // ── WKNavigationDelegate ───────────────────────────────────────────────

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        // Page loaded — swap loading view for web view
        webView.isHidden = false
        loadingView.removeFromSuperview()
    }

    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        loadingView.setStatus("Connection lost. Retrying...")
        // Retry after a delay
        DispatchQueue.main.asyncAfter(deadline: .now() + 3) { [weak self] in
            self?.loadPage()
        }
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        loadingView.setStatus("Waiting for server...")
        DispatchQueue.main.asyncAfter(deadline: .now() + 2) { [weak self] in
            self?.loadPage()
        }
    }

    // Handle download requests (artifact downloads)
    func webView(_ webView: WKWebView, decidePolicyFor navigationResponse: WKNavigationResponse,
                 decisionHandler: @escaping (WKNavigationResponsePolicy) -> Void) {
        if let response = navigationResponse.response as? HTTPURLResponse,
           let contentDisp = response.value(forHTTPHeaderField: "Content-Disposition"),
           contentDisp.contains("attachment") {
            // Open download in default browser
            if let url = response.url {
                NSWorkspace.shared.open(url)
            }
            decisionHandler(.cancel)
            return
        }
        decisionHandler(.allow)
    }

    // ── WKUIDelegate ──────────────────────────────────────────────────────

    // Handle window.open() — open in default browser
    func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration,
                 for navigationAction: WKNavigationAction, windowFeatures: WKWindowFeatures) -> WKWebView? {
        if let url = navigationAction.request.url {
            NSWorkspace.shared.open(url)
        }
        return nil
    }

    // Handle JS alert()
    func webView(_ webView: WKWebView, runJavaScriptAlertPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping () -> Void) {
        let alert = NSAlert()
        alert.messageText = "PRE"
        alert.informativeText = message
        alert.addButton(withTitle: "OK")
        alert.runModal()
        completionHandler()
    }

    // Handle JS confirm()
    func webView(_ webView: WKWebView, runJavaScriptConfirmPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping (Bool) -> Void) {
        let alert = NSAlert()
        alert.messageText = "PRE"
        alert.informativeText = message
        alert.addButton(withTitle: "OK")
        alert.addButton(withTitle: "Cancel")
        completionHandler(alert.runModal() == .alertFirstButtonReturn)
    }

    // Handle JS prompt()
    func webView(_ webView: WKWebView, runJavaScriptTextInputPanelWithPrompt prompt: String,
                 defaultText: String?, initiatedByFrame frame: WKFrameInfo,
                 completionHandler: @escaping (String?) -> Void) {
        let alert = NSAlert()
        alert.messageText = "PRE"
        alert.informativeText = prompt
        alert.addButton(withTitle: "OK")
        alert.addButton(withTitle: "Cancel")
        let input = NSTextField(frame: NSRect(x: 0, y: 0, width: 300, height: 24))
        input.stringValue = defaultText ?? ""
        alert.accessoryView = input
        if alert.runModal() == .alertFirstButtonReturn {
            completionHandler(input.stringValue)
        } else {
            completionHandler(nil)
        }
    }

    // ── Menu Bar ──────────────────────────────────────────────────────────

    func setupMenuBar() {
        let mainMenu = NSMenu()

        // App menu
        let appMenu = NSMenu()
        appMenu.addItem(NSMenuItem(title: "About PRE", action: #selector(showAbout), keyEquivalent: ""))
        appMenu.addItem(.separator())
        appMenu.addItem(NSMenuItem(title: "Quit PRE", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q"))
        let appMenuItem = NSMenuItem()
        appMenuItem.submenu = appMenu
        mainMenu.addItem(appMenuItem)

        // File menu
        let fileMenu = NSMenu(title: "File")
        fileMenu.addItem(NSMenuItem(title: "Terminal Chat", action: #selector(openTerminalChat), keyEquivalent: "t"))
        let fileMenuItem = NSMenuItem()
        fileMenuItem.submenu = fileMenu
        mainMenu.addItem(fileMenuItem)

        // Edit menu (required for Cmd+C/V/X/A to work in WKWebView)
        let editMenu = NSMenu(title: "Edit")
        editMenu.addItem(NSMenuItem(title: "Undo", action: Selector(("undo:")), keyEquivalent: "z"))
        editMenu.addItem(NSMenuItem(title: "Redo", action: Selector(("redo:")), keyEquivalent: "Z"))
        editMenu.addItem(.separator())
        editMenu.addItem(NSMenuItem(title: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x"))
        editMenu.addItem(NSMenuItem(title: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c"))
        editMenu.addItem(NSMenuItem(title: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v"))
        editMenu.addItem(NSMenuItem(title: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a"))
        let editMenuItem = NSMenuItem()
        editMenuItem.submenu = editMenu
        mainMenu.addItem(editMenuItem)

        // View menu
        let viewMenu = NSMenu(title: "View")
        viewMenu.addItem(NSMenuItem(title: "Reload", action: #selector(reloadPage), keyEquivalent: "r"))
        viewMenu.addItem(.separator())
        let fullScreenItem = NSMenuItem(title: "Toggle Full Screen", action: #selector(NSWindow.toggleFullScreen(_:)), keyEquivalent: "f")
        fullScreenItem.keyEquivalentModifierMask = [.command, .control]
        viewMenu.addItem(fullScreenItem)
        let viewMenuItem = NSMenuItem()
        viewMenuItem.submenu = viewMenu
        mainMenu.addItem(viewMenuItem)

        // Window menu
        let windowMenu = NSMenu(title: "Window")
        windowMenu.addItem(NSMenuItem(title: "Minimize", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m"))
        windowMenu.addItem(NSMenuItem(title: "Zoom", action: #selector(NSWindow.performZoom(_:)), keyEquivalent: ""))
        windowMenu.addItem(.separator())
        windowMenu.addItem(NSMenuItem(title: "Close Window", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w"))
        let windowMenuItem = NSMenuItem()
        windowMenuItem.submenu = windowMenu
        mainMenu.addItem(windowMenuItem)

        NSApp.mainMenu = mainMenu
    }

    @objc func reloadPage() {
        webView?.reload()
    }

    // Right-click on the Dock icon: the terminal chat is one step away
    func applicationDockMenu(_ sender: NSApplication) -> NSMenu? {
        let menu = NSMenu()
        let item = NSMenuItem(title: "Terminal Chat", action: #selector(openTerminalChat), keyEquivalent: "")
        item.target = self
        menu.addItem(item)
        return menu
    }

    // Opens Terminal with PRE's terminal chat (PRE Terminal.command in PRE's folder)
    @objc func openTerminalChat() {
        guard FileManager.default.fileExists(atPath: terminalScript) else {
            let alert = NSAlert()
            alert.messageText = "Terminal Chat"
            alert.informativeText = "\(terminalScript) was not found. Run PRE's installer again."
            alert.runModal()
            return
        }
        let task = Process()
        task.executableURL = URL(fileURLWithPath: "/usr/bin/open")
        task.arguments = ["-a", "Terminal", terminalScript]
        try? task.run()
    }

    @objc func showAbout() {
        let alert = NSAlert()
        alert.messageText = "PRE — Personal Reasoning Engine"
        alert.informativeText = "A fully local agentic AI assistant.\n\nVersion 2.0\nhttps://github.com/sunkencity999/pre"
        alert.alertStyle = .informational
        alert.addButton(withTitle: "OK")
        alert.runModal()
    }
}

// ── Main ────────────────────────────────────────────────────────────────────

// --print-paths: say where this app looks for PRE, and exit (no window). For
// the installer's check and the tests.
if CommandLine.arguments.contains("--print-paths") {
    let ok = FileManager.default.fileExists(atPath: preServerScript)
    print("pre-home: \(preHome)")
    print("server-script: \(preServerScript) (\(ok ? "found" : "missing"))")
    print("terminal-script: \(terminalScript) (\(FileManager.default.fileExists(atPath: terminalScript) ? "found" : "missing"))")
    exit(ok ? 0 : 1)
}

let app = NSApplication.shared
app.setActivationPolicy(.regular) // Show in Dock
let delegate = PreDesktopApp()
app.delegate = delegate
app.run()
