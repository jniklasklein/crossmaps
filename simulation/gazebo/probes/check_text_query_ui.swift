// Optional local Safari-engine smoke: swift check_text_query_ui.swift http://127.0.0.1:PORT
// Requires a read-only replay already serving a real CLIP model and capture raster.
import Cocoa
import WebKit

guard CommandLine.arguments.count == 2, let url = URL(string: CommandLine.arguments[1]),
      url.scheme == "http", url.host == "127.0.0.1" else { exit(2) }
let app = NSApplication.shared
app.setActivationPolicy(.accessory)
let view = WKWebView(frame: NSRect(x:0,y:0,width:1200,height:840))
let window = NSWindow(contentRect:view.frame,styleMask:[.borderless],backing:.buffered,defer:false)
window.contentView = view
view.load(URLRequest(url:url))
let deadline=Date().addingTimeInterval(120)
var stage=0, busy=false
let renderedMap = "(()=>{const c=document.getElementById('query-world');return !c.hidden && c.width>0 && c.height>0 && !!c.getContext('webgl') && /[1-9][0-9]* measured points/.test(document.querySelector('#query-caption').textContent)})()"
let source = [
    "Boolean(document.querySelector('#connection')?.textContent.startsWith('Coordinator connected ·') && document.querySelector('#query-source option[value=rover_b]'))",
    "(()=>{let p=document.getElementById('query-text');p.value='watering can';p.dispatchEvent(new Event('input'));document.getElementById('query-go').click();return true})()",
    renderedMap,
    "(()=>{let m=document.getElementById('query-mode');m.value='entities';m.dispatchEvent(new Event('change'));document.getElementById('query-go').click();return true})()",
    renderedMap+" && !!document.querySelector('#query-ranking tbody tr')",
    "(()=>{let s=document.getElementById('query-source'),m=document.getElementById('query-mode');s.value='rover_b';s.dispatchEvent(new Event('change'));m.value='entities';m.dispatchEvent(new Event('change'));document.getElementById('query-go').click();return true})()",
    "Boolean(document.getElementById('query-image').naturalWidth>0 && document.querySelector('#query-ranking tbody tr') && !document.getElementById('query-image').hidden)",
    "(()=>{let m=document.getElementById('query-mode');m.value='heatmap';m.dispatchEvent(new Event('change'));document.getElementById('query-go').click();return true})()",
    "Boolean(document.getElementById('query-image').naturalWidth>0 && !document.getElementById('query-image').hidden && !document.querySelector('#query-ranking tr') && document.getElementById('query-caption').textContent.includes('image-patch heatmap'))",
    "(()=>{document.getElementById('query-clear').click();return document.getElementById('query-result').hidden && !document.getElementById('query-image').hasAttribute('src')})()"
]
let timer=Timer.scheduledTimer(withTimeInterval:0.4,repeats:true){ _ in
    if Date()>deadline {
        print("WebKit query smoke timed out at step \(stage)")
        view.evaluateJavaScript("document.querySelector('#query-status')?.textContent"){ result,_ in
            print(result ?? "No query status");exit(1)
        }
        return
    }
    if busy{return}
    busy=true
    view.evaluateJavaScript(source[stage]){ value,_ in
        busy=false
        if let ok=value as? Bool,ok {
            stage+=1
            if stage==source.count{print("WebKit: both shared-map modes rendered in WebGL, both camera modes rendered real JPEGs, entity rankings and clear passed");exit(0)}
        }
    }
}
app.run()
