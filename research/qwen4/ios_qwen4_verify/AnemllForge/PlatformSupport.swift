import Foundation
import SwiftUI
import WebKit

#if os(iOS)
import SafariServices
import UIKit
#elseif os(macOS)
import AppKit
import IOKit.ps
#endif

// MARK: - Cross-Platform App, Clipboard, Device & Memory Helpers

enum PlatformPasteboard {
    static func copy(_ text: String) {
        #if os(iOS)
        UIPasteboard.general.string = text
        #elseif os(macOS)
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(text, forType: .string)
        #endif
    }
}

@MainActor
enum PlatformApp {
    #if os(macOS)
    private static var sleepAssertion: NSObjectProtocol?
    #endif

    static func setIdleTimerDisabled(_ disabled: Bool) {
        #if os(iOS)
        UIApplication.shared.isIdleTimerDisabled = disabled
        #elseif os(macOS)
        if disabled {
            if sleepAssertion == nil {
                sleepAssertion = ProcessInfo.processInfo.beginActivity(
                    options: [.idleSystemSleepDisabled, .userInitiated],
                    reason: "Anemll Forge on-device inference / download"
                )
            }
        } else if let tok = sleepAssertion {
            ProcessInfo.processInfo.endActivity(tok)
            sleepAssertion = nil
        }
        #endif
    }

    static func openURL(_ url: URL) {
        #if os(iOS)
        UIApplication.shared.open(url)
        #elseif os(macOS)
        NSWorkspace.shared.open(url)
        #endif
    }

    static func revealInFinder(_ url: URL) {
        #if os(macOS)
        NSWorkspace.shared.activateFileViewerSelecting([url])
        #else
        _ = url
        #endif
    }

    static func chooseDirectory(initialURL: URL?, prompt: String = "Select Weights Folder") -> URL? {
        #if os(macOS)
        let panel = NSOpenPanel()
        panel.title = prompt
        panel.message = "Choose a folder to store or load Anemll Forge Qwen4 weights, CoreAI ANE bundles, and chat sessions."
        panel.prompt = "Select"
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        if let initialURL {
            panel.directoryURL = initialURL
        }
        return panel.runModal() == .OK ? panel.url : nil
        #else
        _ = initialURL
        _ = prompt
        return nil
        #endif
    }
}

enum PlatformDevice {
    static var osPlatformName: String {
        #if os(iOS)
        return "iOS"
        #elseif os(macOS)
        return "macOS"
        #else
        return "Apple OS"
        #endif
    }

    static var cpuBrandString: String {
        var size = 0
        if sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0) == 0, size > 1 {
            var buf = [CChar](repeating: 0, count: size)
            if sysctlbyname("machdep.cpu.brand_string", &buf, &size, nil, 0) == 0 {
                return String(cString: buf).trimmingCharacters(in: .whitespacesAndNewlines)
            }
        }
        return ""
    }

    static var hwModelString: String {
        var size = 0
        #if os(macOS)
        let key = "hw.model"
        #else
        let key = "hw.machine"
        #endif
        if sysctlbyname(key, nil, &size, nil, 0) == 0, size > 1 {
            var buf = [CChar](repeating: 0, count: size)
            if sysctlbyname(key, &buf, &size, nil, 0) == 0 {
                return String(cString: buf).trimmingCharacters(in: .whitespacesAndNewlines)
            }
        }
        return "Apple"
    }

    @MainActor
    static func batteryAndDeviceLine(chipArch: String) -> (battery: String, device: String) {
        #if os(iOS)
        UIDevice.current.isBatteryMonitoringEnabled = true
        let batLevel = UIDevice.current.batteryLevel
        let batState: String
        switch UIDevice.current.batteryState {
        case .charging:  batState = "charging"
        case .full:      batState = "full"
        case .unplugged: batState = "unplugged"
        default:         batState = "unknown"
        }
        let batStr = batLevel >= 0 ? String(format: "%.0f%% (%@)", batLevel * 100.0, batState) : "unknown"
        let devStr = "\(UIDevice.current.model) · iOS \(UIDevice.current.systemVersion) · Chip \(chipArch)"
        return (batStr, devStr)
        #elseif os(macOS)
        var batStr = "AC Power"
        if let snap = IOPSCopyPowerSourcesInfo()?.takeRetainedValue(),
           let list = IOPSCopyPowerSourcesList(snap)?.takeRetainedValue() as? [CFTypeRef],
           let first = list.first,
           let desc = IOPSGetPowerSourceDescription(snap, first)?.takeUnretainedValue() as? [String: Any] {
            let cap = desc[kIOPSCurrentCapacityKey as String] as? Int
            let maxCap = desc[kIOPSMaxCapacityKey as String] as? Int
            let charging = (desc[kIOPSIsChargingKey as String] as? Bool) ?? false
            let source = (desc[kIOPSPowerSourceStateKey as String] as? String) ?? ""
            if let cap, let maxCap, maxCap > 0 {
                let pct = Int(round(Double(cap) * 100.0 / Double(maxCap)))
                let st = charging ? "charging" : (source == (kIOPSACPowerValue as String) ? "AC" : "battery")
                batStr = "\(pct)% (\(st))"
            }
        }
        let v = ProcessInfo.processInfo.operatingSystemVersion
        let osStr = v.patchVersion > 0 ? "\(v.majorVersion).\(v.minorVersion).\(v.patchVersion)" : "\(v.majorVersion).\(v.minorVersion)"
        let cpu = cpuBrandString.isEmpty ? hwModelString : "\(cpuBrandString) (\(hwModelString))"
        let devStr = "\(cpu) · macOS \(osStr) · Chip \(chipArch)"
        return (batStr, devStr)
        #endif
    }
}

enum PlatformMemory {
    /// Returns available memory in decimal MB (matches `os_proc_available_memory() / 1e6` on iOS).
    static func availableMemoryMB() -> Double {
        #if os(iOS)
        return Double(os_proc_available_memory()) / 1e6
        #elseif os(macOS)
        var vm = vm_statistics64_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64_data_t>.stride / MemoryLayout<integer_t>.stride)
        let kr = withUnsafeMutablePointer(to: &vm) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics64(mach_host_self(), HOST_VM_INFO64, $0, &count)
            }
        }
        let page = UInt64(vm_kernel_page_size)
        if kr == KERN_SUCCESS {
            let availPages = UInt64(vm.free_count) + UInt64(vm.inactive_count) + UInt64(vm.purgeable_count)
            return Double(availPages * page) / 1e6
        }
        let phys = Double(ProcessInfo.processInfo.physicalMemory) / 1e6
        return max(0.0, phys - max(0.0, hybridPhysFootprintMBPublic()))
        #endif
    }
}

// MARK: - Cross-Platform SwiftUI Modifiers

extension View {
    @ViewBuilder
    func platformInlineNavTitle() -> some View {
        #if os(iOS)
        self.navigationBarTitleDisplayMode(.inline)
        #else
        self
        #endif
    }

    @ViewBuilder
    func platformNoAutocap() -> some View {
        #if os(iOS)
        self.textInputAutocapitalization(.never)
        #else
        self
        #endif
    }

    @ViewBuilder
    func platformInteractiveKeyboardDismiss() -> some View {
        #if os(iOS)
        self.scrollDismissesKeyboard(.interactively)
        #else
        self
        #endif
    }
}

enum PlatformToolbarPlacement {
    static var leading: ToolbarItemPlacement {
        #if os(iOS)
        return .topBarLeading
        #else
        return .cancellationAction
        #endif
    }

    static var trailing: ToolbarItemPlacement {
        #if os(iOS)
        return .topBarTrailing
        #else
        return .confirmationAction
        #endif
    }
}

// MARK: - macOS Native HTML Preview Window & Share/Save Support

#if os(macOS)
@MainActor
private final class MacHTMLPreviewWindowController: NSWindowController, NSWindowDelegate, WKScriptMessageHandler {
    private var webView: WKWebView!
    private var html: String
    private let pageTitle: String
    private let onFixWithAI: ((String) -> Void)?
    private let onAskWithSnapshot: ((Data) -> Void)?
    private var reportedErrors: [String] = []
    private var errorBannerView: NSView?
    private var errorLabel: NSTextField?
    private static var openControllers: [MacHTMLPreviewWindowController] = []

    init(html: String, title: String, onFixWithAI: ((String) -> Void)?, onAskWithSnapshot: ((Data) -> Void)? = nil) {
        self.html = html
        self.pageTitle = title
        self.onFixWithAI = onFixWithAI
        self.onAskWithSnapshot = onAskWithSnapshot

        let win = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 960, height: 720),
            styleMask: [.titled, .closable, .resizable, .miniaturizable],
            backing: .buffered,
            defer: false
        )
        win.title = title
        win.center()
        win.isReleasedWhenClosed = false
        super.init(window: win)
        win.delegate = self
        setupContent()
        Self.openControllers.append(self)
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { fatalError() }

    private func setupContent() {
        guard let contentView = window?.contentView else { return }

        let bar = NSView()
        bar.translatesAutoresizingMaskIntoConstraints = false
        bar.wantsLayer = true
        bar.layer?.backgroundColor = NSColor(calibratedRed: 0.08, green: 0.09, blue: 0.13, alpha: 1.0).cgColor

        let reloadBtn = NSButton(title: "Reload", target: self, action: #selector(reloadHTML))
        reloadBtn.bezelStyle = .rounded
        reloadBtn.translatesAutoresizingMaskIntoConstraints = false

        let saveBtn = NSButton(title: "Save HTML...", target: self, action: #selector(saveHTML))
        saveBtn.bezelStyle = .rounded
        saveBtn.translatesAutoresizingMaskIntoConstraints = false

        let browserBtn = NSButton(title: "Open in Browser", target: self, action: #selector(openInBrowser))
        browserBtn.bezelStyle = .rounded
        browserBtn.translatesAutoresizingMaskIntoConstraints = false

        let askAiBtn = NSButton(title: "Ask Qwen4 (Vision)", target: self, action: #selector(askWithSnapshotTapped))
        askAiBtn.bezelStyle = .rounded
        askAiBtn.translatesAutoresizingMaskIntoConstraints = false
        askAiBtn.isHidden = (onAskWithSnapshot == nil || !ModelWeightsManager.hasVisionAdapter())

        bar.addSubview(reloadBtn)
        bar.addSubview(saveBtn)
        bar.addSubview(browserBtn)
        bar.addSubview(askAiBtn)

        let cfg = WKWebViewConfiguration()
        cfg.defaultWebpagePreferences.allowsContentJavaScript = true
        let ucc = WKUserContentController()
        ucc.add(self, name: "anemllErr")
        let hookJS = """
        (function(){
          function send(msg){ try{ window.webkit.messageHandlers.anemllErr.postMessage(String(msg)); }catch(e){} }
          window.addEventListener('error', function(e){
            var loc = (e.lineno ? (' (line ' + e.lineno + (e.colno ? (':' + e.colno) : '') + ')') : '');
            send((e.message || 'Script error') + loc);
          });
          window.addEventListener('unhandledrejection', function(e){
            var r = e.reason;
            send('Unhandled promise rejection: ' + (r && r.message ? r.message : String(r)));
          });
          var origErr = console.error;
          console.error = function(){
            try { send('console.error: ' + Array.prototype.slice.call(arguments).map(String).join(' ')); } catch(e) {}
            if (origErr) origErr.apply(console, arguments);
          };
        })();
        """
        ucc.addUserScript(WKUserScript(source: hookJS, injectionTime: .atDocumentStart, forMainFrameOnly: false))
        cfg.userContentController = ucc

        let wv = WKWebView(frame: .zero, configuration: cfg)
        wv.translatesAutoresizingMaskIntoConstraints = false
        self.webView = wv

        contentView.addSubview(bar)
        contentView.addSubview(wv)

        NSLayoutConstraint.activate([
            bar.topAnchor.constraint(equalTo: contentView.topAnchor),
            bar.leadingAnchor.constraint(equalTo: contentView.leadingAnchor),
            bar.trailingAnchor.constraint(equalTo: contentView.trailingAnchor),
            bar.heightAnchor.constraint(equalToConstant: 42),

            reloadBtn.leadingAnchor.constraint(equalTo: bar.leadingAnchor, constant: 12),
            reloadBtn.centerYAnchor.constraint(equalTo: bar.centerYAnchor),
            saveBtn.leadingAnchor.constraint(equalTo: reloadBtn.trailingAnchor, constant: 8),
            saveBtn.centerYAnchor.constraint(equalTo: bar.centerYAnchor),
            browserBtn.leadingAnchor.constraint(equalTo: saveBtn.trailingAnchor, constant: 8),
            browserBtn.centerYAnchor.constraint(equalTo: bar.centerYAnchor),
            askAiBtn.trailingAnchor.constraint(equalTo: bar.trailingAnchor, constant: -12),
            askAiBtn.centerYAnchor.constraint(equalTo: bar.centerYAnchor),

            wv.topAnchor.constraint(equalTo: bar.bottomAnchor),
            wv.leadingAnchor.constraint(equalTo: contentView.leadingAnchor),
            wv.trailingAnchor.constraint(equalTo: contentView.trailingAnchor),
            wv.bottomAnchor.constraint(equalTo: contentView.bottomAnchor),
        ])

        wv.loadHTMLString(html, baseURL: nil)
    }

    func focusWebView() {
        window?.makeFirstResponder(webView)
    }

    @objc private func reloadHTML() {
        reportedErrors.removeAll()
        errorBannerView?.removeFromSuperview()
        errorBannerView = nil
        webView.loadHTMLString(html, baseURL: nil)
        window?.makeFirstResponder(webView)
    }

    @objc private func saveHTML() {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = "\(pageTitle).html"
        panel.allowedContentTypes = [.html]
        if panel.runModal() == .OK, let url = panel.url {
            try? html.write(to: url, atomically: true, encoding: .utf8)
        }
    }

    @objc private func openInBrowser() {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("anemll_preview_\(Int(Date().timeIntervalSince1970)).html")
        try? html.write(to: tmp, atomically: true, encoding: .utf8)
        NSWorkspace.shared.open(tmp)
    }

    @objc private func fixWithAITapped() {
        let summary = reportedErrors.prefix(6).joined(separator: "\n")
        close()
        onFixWithAI?(summary)
    }

    @objc private func askWithSnapshotTapped() {
        guard let wv = webView, let cb = onAskWithSnapshot else { return }
        wv.takeSnapshot(with: nil) { [weak self] image, _ in
            guard let image,
                  let tiff = image.tiffRepresentation,
                  let rep = NSBitmapImageRep(data: tiff),
                  let jpeg = rep.representation(using: .jpeg, properties: [.compressionFactor: 0.88]) else {
                return
            }
            Task { @MainActor in
                self?.close()
                cb(jpeg)
            }
        }
    }

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        guard message.name == "anemllErr", let msg = message.body as? String, !msg.isEmpty else { return }
        if !reportedErrors.contains(msg) {
            reportedErrors.append(msg)
        }
        showErrorBanner()
    }

    private func showErrorBanner() {
        guard let contentView = window?.contentView else { return }
        let msg = reportedErrors.first ?? "JavaScript runtime error"
        let suffix = reportedErrors.count > 1 ? " (+\(reportedErrors.count - 1) more)" : ""
        if let lbl = errorLabel {
            lbl.stringValue = "JS Error: \(msg)\(suffix)"
            return
        }
        let banner = NSView()
        banner.translatesAutoresizingMaskIntoConstraints = false
        banner.wantsLayer = true
        banner.layer?.backgroundColor = NSColor(calibratedRed: 0.45, green: 0.08, blue: 0.10, alpha: 0.96).cgColor
        banner.layer?.cornerRadius = 8

        let lbl = NSTextField(wrappingLabelWithString: "JS Error: \(msg)\(suffix)")
        lbl.textColor = .white
        lbl.font = .monospacedSystemFont(ofSize: 12, weight: .medium)
        lbl.translatesAutoresizingMaskIntoConstraints = false

        let fixBtn = NSButton(title: "Fix with AI", target: self, action: #selector(fixWithAITapped))
        fixBtn.bezelStyle = .rounded
        fixBtn.translatesAutoresizingMaskIntoConstraints = false

        banner.addSubview(lbl)
        banner.addSubview(fixBtn)
        contentView.addSubview(banner)

        NSLayoutConstraint.activate([
            banner.leadingAnchor.constraint(equalTo: contentView.leadingAnchor, constant: 12),
            banner.trailingAnchor.constraint(equalTo: contentView.trailingAnchor, constant: -12),
            banner.bottomAnchor.constraint(equalTo: contentView.bottomAnchor, constant: -12),

            lbl.leadingAnchor.constraint(equalTo: banner.leadingAnchor, constant: 12),
            lbl.topAnchor.constraint(equalTo: banner.topAnchor, constant: 10),
            lbl.bottomAnchor.constraint(equalTo: banner.bottomAnchor, constant: -10),
            lbl.trailingAnchor.constraint(equalTo: fixBtn.leadingAnchor, constant: -12),

            fixBtn.trailingAnchor.constraint(equalTo: banner.trailingAnchor, constant: -12),
            fixBtn.centerYAnchor.constraint(equalTo: banner.centerYAnchor),
        ])
        self.errorBannerView = banner
        self.errorLabel = lbl
    }

    func windowWillClose(_ notification: Notification) {
        webView?.configuration.userContentController.removeScriptMessageHandler(forName: "anemllErr")
        Self.openControllers.removeAll { $0 === self }
    }
}

@MainActor
enum MacHTMLPreviewBridge {
    static func present(html: String, title: String, onFixWithAI: ((String) -> Void)?, onAskWithSnapshot: ((Data) -> Void)? = nil) {
        let wc = MacHTMLPreviewWindowController(html: html, title: title, onFixWithAI: onFixWithAI, onAskWithSnapshot: onAskWithSnapshot)
        wc.showWindow(nil)
        wc.window?.makeKeyAndOrderFront(nil)
        wc.focusWebView()
    }

    static func saveOrShare(html: String, suggestedFilename: String?) {
        let panel = NSSavePanel()
        let base = suggestedFilename?.trimmingCharacters(in: .whitespacesAndNewlines) ?? "anemll_forge_preview"
        panel.nameFieldStringValue = base.lowercased().hasSuffix(".html") ? base : "\(base).html"
        panel.allowedContentTypes = [.html]
        if panel.runModal() == .OK, let url = panel.url {
            try? html.write(to: url, atomically: true, encoding: .utf8)
        }
    }
}
#endif
