import QtQuick
import QtWebView

Item {
    id: root
    signal navStarted(string url)
    signal pageReady(string url)
    signal loadFailed(string errorText)
    signal jsResult(int reqId, string payload)

    WebView {
        id: webView
        anchors.fill: parent
        onLoadingChanged: function(loadRequest) {
            var u = loadRequest.url ? loadRequest.url.toString() : ""
            if (loadRequest.status === WebView.LoadStartedStatus) {
                root.navStarted(u)
            } else if (loadRequest.status === WebView.LoadSucceededStatus) {
                root.pageReady(u)
            } else if (loadRequest.status === WebView.LoadFailedStatus) {
                root.loadFailed(loadRequest.errorString || "WebView2 加载失败")
            }
        }
    }

    function loadHtmlContent(html) {
        webView.loadHtml(html, "")
    }

    function evalJs(reqId, code) {
        webView.runJavaScript(code, function(result) {
            var encoded = ""
            try {
                encoded = JSON.stringify({ ok: true, value: result === undefined ? null : result })
            } catch (err) {
                encoded = JSON.stringify({ ok: false, error: String(err) })
            }
            root.jsResult(reqId, encoded)
        })
    }
}
