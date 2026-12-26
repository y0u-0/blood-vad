// Opens a page in WebKit, Safari's engine, until the test server stops it.
import AppKit
import WebKit
let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 500, height: 300), styleMask: [.titled], backing: .buffered, defer: false)
let page = WKWebView(frame: window.contentView!.bounds, configuration: WKWebViewConfiguration())
window.contentView = page
window.orderFrontRegardless()
page.load(URLRequest(url: URL(string: CommandLine.arguments[1])!))
app.run()
