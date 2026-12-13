package org.crashtrack.roadsafety;

import android.app.Activity;
import android.content.Intent;
import android.net.Uri;
import android.os.Bundle;
import android.webkit.JavascriptInterface;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import org.json.JSONArray;
import org.json.JSONObject;
import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity {
    private static final int PICK_FILE = 42;
    private WebView web;
    private ValueCallback<Uri[]> fileCallback;
    private final ExecutorService worker = Executors.newSingleThreadExecutor();

    @Override public void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().setStatusBarColor(android.graphics.Color.rgb(12,20,32));
        getWindow().setNavigationBarColor(android.graphics.Color.rgb(12,20,32));
        web = new WebView(this);
        web.setBackgroundColor(android.graphics.Color.rgb(12,20,32));
        web.getSettings().setJavaScriptEnabled(true);
        web.getSettings().setDomStorageEnabled(true);
        web.getSettings().setAllowFileAccess(true);
        web.getSettings().setAllowContentAccess(true);
        web.addJavascriptInterface(new Bridge(), "RoadApp");
        web.setWebViewClient(new WebViewClient());
        web.setWebChromeClient(new WebChromeClient() {
            @Override public boolean onShowFileChooser(WebView view, ValueCallback<Uri[]> callback, FileChooserParams params) {
                if (fileCallback != null) fileCallback.onReceiveValue(null);
                fileCallback = callback;
                pickFile(); return true;
            }
        });
        setContentView(web);
        web.loadUrl("file:///android_asset/index.html");
    }

    private void pickFile() {
        Intent intent = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        intent.addCategory(Intent.CATEGORY_OPENABLE);
        intent.setType("*/*");
        intent.putExtra(Intent.EXTRA_MIME_TYPES, new String[]{"text/csv","text/comma-separated-values","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet","application/octet-stream"});
        startActivityForResult(intent, PICK_FILE);
    }

    @Override protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode != PICK_FILE) return;
        Uri uri = resultCode == RESULT_OK && data != null ? data.getData() : null;
        if (fileCallback != null) {
            fileCallback.onReceiveValue(uri == null ? null : new Uri[]{uri});
            fileCallback = null;
        }
    }

    private class Bridge {
        @JavascriptInterface public void findPhotos(double lat, double lon, int radius, String callback) {
            worker.execute(() -> {
                String result = "[]";
                try {
                    String query = "lat="+lat+"&lng="+lon+"&radius="+Math.max(1,Math.min(500,radius))+"&zoomLevel=18&itemsPerPage=30&join=sequence&orderBy=id&orderDirection=desc";
                    HttpURLConnection c = (HttpURLConnection)new URL("https://api.kartaview.org/2.0/photo/?"+query).openConnection();
                    c.setConnectTimeout(12000); c.setReadTimeout(15000); c.setRequestProperty("Accept","application/json");
                    try (BufferedReader r = new BufferedReader(new InputStreamReader(c.getInputStream(), StandardCharsets.UTF_8))) { StringBuilder s = new StringBuilder(); String line; while ((line=r.readLine())!=null) s.append(line); result=normalizePhotos(s.toString(),lat,lon); }
                    c.disconnect();
                } catch (Exception ignored) {}
                final String value = result;
                runOnUiThread(() -> web.evaluateJavascript(callback + "(" + value + ")", null));
            });
        }
    }

    private String normalizePhotos(String raw, double lat, double lon) throws Exception {
        JSONObject root = new JSONObject(raw).optJSONObject("result"); JSONArray source = root == null ? new JSONArray() : root.optJSONArray("data"); JSONArray out = new JSONArray();
        if (source == null) return out.toString();
        for (int i=0; i<source.length(); i++) {
            JSONObject p=source.optJSONObject(i); if (p==null) continue;
            double a=p.optDouble("lat",p.optDouble("latitude",Double.NaN)), b=p.optDouble("lng",p.optDouble("lon",Double.NaN));
            if (Double.isNaN(a)||Double.isNaN(b)) continue;
            JSONArray images = new JSONArray();
            String[] fields = {"imageProcUrl","imageThUrl","imageLthUrl","fileurlProc","fileurlTh","fileurlLTh"};
            for (String field : fields) addSafePhotoUrl(images, p.optString(field, ""));
            String rawUrl = p.optString("fileurl", "");
            if (!rawUrl.isEmpty()) for (String size : new String[]{"proc","th","lth","wrapped_proc"})
                addSafePhotoUrl(images, rawUrl.replace("[[sizeprefix]]", size).replace("{{sizeprefix}}", size));
            if (images.length() == 0) continue;
            double d=6371008.8*2*Math.asin(Math.sqrt(Math.pow(Math.sin(Math.toRadians(a-lat)/2),2)+Math.cos(Math.toRadians(lat))*Math.cos(Math.toRadians(a))*Math.pow(Math.sin(Math.toRadians(b-lon)/2),2)));
            JSONObject item=new JSONObject(); item.put("lat",a); item.put("lon",b); item.put("distance",Math.round(d)); item.put("image",images.optString(0)); item.put("images",images); item.put("captured",p.optString("shotDate",p.optString("dateAdded",""))); item.put("id",p.optString("id","")); out.put(item);
        }
        return out.toString();
    }

    private void addSafePhotoUrl(JSONArray urls, String value) {
        if (value == null || value.trim().isEmpty()) return;
        String image = value.trim();
        if (image.startsWith("//")) image = "https:" + image;
        if (image.startsWith("http://")) image = "https://" + image.substring(7);
        try {
            URL parsed = new URL(image);
            String host = parsed.getHost().toLowerCase(java.util.Locale.ROOT);
            if (!"https".equals(parsed.getProtocol()) || !(host.equals("kartaview.org") || host.endsWith(".kartaview.org") || host.equals("openstreetcam.org") || host.endsWith(".openstreetcam.org"))) return;
            for (int i=0; i<urls.length(); i++) if (image.equals(urls.optString(i))) return;
            urls.put(image);
        } catch (Exception ignored) {}
    }

    @Override public void onBackPressed() { if (web != null && web.canGoBack()) web.goBack(); else super.onBackPressed(); }
    @Override protected void onDestroy() { if (web != null) web.destroy(); worker.shutdownNow(); super.onDestroy(); }
}
