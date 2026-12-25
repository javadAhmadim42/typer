package ir.javad.typer;

import android.Manifest;
import android.app.Activity;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.os.Bundle;
import android.provider.Settings;
import android.webkit.JavascriptInterface;
import android.webkit.WebResourceRequest;
import android.webkit.WebView;
import android.webkit.WebViewClient;

public class Main extends Activity {
  private WebView w;
  private Asr asr;

  @Override public void onCreate(Bundle s) {
    super.onCreate(s);
    asr = new Asr(this);
    w = new WebView(this);
    w.getSettings().setJavaScriptEnabled(true);
    w.getSettings().setDomStorageEnabled(true);
    w.addJavascriptInterface(this, "app");
    w.setWebViewClient(new WebViewClient() {
      @Override public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest req) {
        try { startActivity(new Intent(Intent.ACTION_VIEW, req.getUrl())); }
        catch (Exception ignored) { }
        return true;
      }
    });
    w.loadUrl("file:///android_asset/index.html");
    setContentView(w);
    w.setFitsSystemWindows(true);
    requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, 1);
  }

  @Override protected void onPause() { super.onPause(); asr.stop(); }
  @Override protected void onResume() { super.onResume(); js("if(window.sync)sync()"); }
  @Override public void onTrimMemory(int level) {
    super.onTrimMemory(level);
    asr.releaseModels();
  }
  @Override protected void onDestroy() {
    asr.stop();
    asr.releaseModels();
    super.onDestroy();
  }

  @JavascriptInterface public String selectedEngine() { return asr.selectedEngine(); }
  @JavascriptInterface public boolean setEngine(String id) { return asr.selectEngine(id); }
  @JavascriptInterface public boolean modelDownloaded(String id) { return asr.modelDownloaded(id); }
  @JavascriptInterface public boolean modelDownloading(String id) { return asr.modelDownloading(id); }
  @JavascriptInterface public void cancelModel(String id) { asr.cancelModel(id); }

  @JavascriptInterface public void downloadModel(String id) {
    new Thread(() -> {
      boolean ok = false;
      String message;
      try {
        asr.downloadModel(id, (modelId, percent) -> js("modelDownloadProgress("
            + org.json.JSONObject.quote(modelId) + "," + percent + ")"));
        ok = true;
        message = "دانلود و بررسی یکپارچگی مدل کامل شد؛ حالا می‌توانی آن را انتخاب کنی";
      } catch (Exception e) {
        message = e.getMessage() == null ? "خطا در دانلود مدل" : e.getMessage();
      }
      js("modelDownloadFinished(" + org.json.JSONObject.quote(id) + "," + ok + ","
          + org.json.JSONObject.quote(message) + ")");
    }).start();
  }

  @JavascriptInterface public void deleteModel(String id) {
    try {
      asr.deleteModel(id);
      js("modelDeleted(" + org.json.JSONObject.quote(id) + ")");
    } catch (Exception e) {
      js("modelActionError(" + org.json.JSONObject.quote(
          e.getMessage() == null ? "خطا در حذف مدل" : e.getMessage()) + ")");
    }
  }

  @JavascriptInterface public boolean floating() {
    String enabled = Settings.Secure.getString(getContentResolver(), Settings.Secure.ENABLED_ACCESSIBILITY_SERVICES);
    ComponentName service = new ComponentName(this, Mic.class);
    String flattened = service.flattenToString();
    String packagePrefix = getPackageName() + "/";
    if (enabled == null) return false;
    for (String item : enabled.split(":")) {
      if (item.equalsIgnoreCase(flattened) || item.toLowerCase().contains(packagePrefix.toLowerCase())) return true;
    }
    return false;
  }

  private void js(String code) { runOnUiThread(() -> { if (w != null) w.evaluateJavascript(code, null); }); }

  @JavascriptInterface public void mic() {
    if (asr.recording()) { asr.stop(); js("state(2)"); return; }
    if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != 0) {
      requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, 1);
      return;
    }
    js("state(1)");
    asr.start(p -> js("partial(" + org.json.JSONObject.quote(p) + ")"),
        t -> js("result(" + org.json.JSONObject.quote(t) + ")"));
  }

  @JavascriptInterface public void copy(String t) {
    ClipboardManager clipboard = (ClipboardManager) getSystemService(CLIPBOARD_SERVICE);
    if (clipboard != null) clipboard.setPrimaryClip(ClipData.newPlainText("text", t));
  }

  @JavascriptInterface public void setup() {
    startActivity(new Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS));
  }
}
