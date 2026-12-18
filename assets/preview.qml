import QtQuick
import QtWebView

Item {
    id: root
    signal pageReady()
    signal loadFailed(string errorText)

    WebView {
        id: webView
        anchors.fill: parent
        onLoadingChanged: function(loadRequest) {
            if (loadRequest.status === WebView.LoadSucceededStatus) {
                root.pageReady()
            } else if (loadRequest.status === WebView.LoadFailedStatus) {
                root.loadFailed(loadRequest.errorString || "WebView2 加载失败")
            }
        }
    }

    function loadHtmlContent(html) {
        webView.loadHtml(html, "")
    }

    function evalJs(code) {
        webView.runJavaScript(code)
    }
}
