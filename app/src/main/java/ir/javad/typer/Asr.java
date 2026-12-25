package ir.javad.typer;

import android.content.Context;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;

import com.k2fsa.sherpa.onnx.OfflineModelConfig;
import com.k2fsa.sherpa.onnx.OfflineNemoEncDecCtcModelConfig;
import com.k2fsa.sherpa.onnx.OfflineRecognizer;
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig;
import com.k2fsa.sherpa.onnx.OfflineStream;
import com.k2fsa.sherpa.onnx.OfflineTransducerModelConfig;
import com.k2fsa.sherpa.onnx.OfflineWhisperModelConfig;

import java.io.BufferedReader;
import java.io.BufferedInputStream;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.FileReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.security.MessageDigest;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashSet;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

/** ضبط صدا و تشخیص گفتار آفلاین با TinyASR یا مدل‌های sherpa-onnx. */
class Asr {
  interface Done { void text(String t); }
  interface DownloadProgress { void progress(String id, int percent); }

  private static final String PREFS = "asr";
  private static final String ENGINE_KEY = "engine";
  private static final String TINY = "tiny";
  private static final String KOOCHIK = "koochik";
  private static final String RIZEH = "rizeh";
  private static final String WHISPER = "whisper";
  private static final Set<String> DOWNLOADABLE =
      Collections.unmodifiableSet(new HashSet<String>(Arrays.asList(KOOCHIK, RIZEH, WHISPER)));

  private final Context c;
  private volatile boolean on;
  private OfflineRecognizer sherpaRecognizer;
  private String loadedSherpaEngine = "";
  private final Object sherpaLock = new Object();
  private final Set<String> activeDownloads = ConcurrentHashMap.newKeySet();
  private final Set<String> cancelRequests = ConcurrentHashMap.newKeySet();

  Asr(Context c) { this.c = c.getApplicationContext(); }

  private static final class ModelFile {
    final String name;
    final String url;
    final long size;
    final String sha256;

    ModelFile(String name, String url, long size, String sha256) {
      this.name = name;
      this.url = url;
      this.size = size;
      this.sha256 = sha256;
    }
  }

  private static final class ModelSpec {
    final String id;
    final ModelFile[] files;

    ModelSpec(String id, ModelFile[] files) {
      this.id = id;
      this.files = files;
    }

    long totalSize() {
      long total = 0;
      for (ModelFile file : files) total += file.size;
      return total;
    }
  }

  private static ModelSpec modelSpec(String id) {
    if (KOOCHIK.equals(id)) {
      // Official Koochik weights, dynamically quantised by the pack publisher.
      // The ONNX metadata (normalize_type="") must remain unchanged: this model
      // consumes un-normalised NeMo log-mel features.
      String base = "https://huggingface.co/blackorbs/shenava-koochik-sherpa-onnx-int8/resolve/"
          + "2d0936ec41bb776fe1f0e551c7cc1207d87bd3ef/";
      return new ModelSpec(id, new ModelFile[] {
          new ModelFile("model.int8.onnx", base + "model.int8.onnx", 131954245L,
              "e5332172fb0ab1540575bc670b1f769dbc2d1fa527ab2a5543f816c7a913a424"),
          new ModelFile("tokens.txt", base + "tokens.txt", 12236L,
              "8e192963f6e666dfa5721e5cbd4710bc1ef592460a45f08cefc94b2db16a6954")
      });
    }
    if (RIZEH.equals(id)) {
      String base = "https://huggingface.co/Reza2kn/Shenava-Rizeh-v1.6-sherpa-onnx/resolve/"
          + "e0041d673d4b2e240401e222fa74a4a2dabbe1d4/";
      return new ModelSpec(id, new ModelFile[] {
          new ModelFile("encoder.int8.onnx", base + "encoder.int8.onnx", 67748726L,
              "0d2e36475b49528b0e3244d0895e9db96bc7b6b7bb116beb828fb30a430d0b5c"),
          new ModelFile("decoder.int8.onnx", base + "decoder.int8.onnx", 1349262L,
              "b3f387465eb5ee9ba4439154e18b7e9b791c80a27f4045b9d2f2fffa7ebca8a4"),
          new ModelFile("joiner.int8.onnx", base + "joiner.int8.onnx", 1074556L,
              "b5d9666767861168751c69bce154f4f345f221bc8b34d80100ff0d10ade2ad8b"),
          new ModelFile("tokens.txt", base + "tokens.txt", 24255L, null)
      });
    }
    if (WHISPER.equals(id)) {
      String base = "https://huggingface.co/Maximilian228/Geode-STT-whisper-turbo-fa/resolve/"
          + "5877dfd6419f53f108c0be3d877a066192544731/";
      return new ModelSpec(id, new ModelFile[] {
          new ModelFile("encoder.int8.onnx", base + "turbo-encoder.int8.onnx", 674622347L,
              "9d19a135300c69f1cb4e24e34fa59623ec841b71b3e981d4cbdae3895d459acb"),
          new ModelFile("decoder.int8.onnx", base + "turbo-decoder.int8.onnx", 361070805L,
              "2f0f95327248037d59eccf98337b00215f2fc0ee4c8d0f9dd71d8d016ca090b8"),
          new ModelFile("tokens.txt", base + "turbo-tokens.txt", 866987L, null)
      });
    }
    return null;
  }

  private static boolean isDownloadable(String id) {
    return id != null && DOWNLOADABLE.contains(id);
  }

  String selectedEngine() {
    String id = c.getSharedPreferences(PREFS, Context.MODE_PRIVATE).getString(ENGINE_KEY, TINY);
    if (!TINY.equals(id) && (!isDownloadable(id) || !modelDownloaded(id))) {
      c.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putString(ENGINE_KEY, TINY).apply();
      return TINY;
    }
    return id;
  }

  boolean selectEngine(String id) {
    if (id == null || !(TINY.equals(id) || isDownloadable(id))) return false;
    if (on || (!TINY.equals(id) && !modelDownloaded(id))) return false;
    c.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putString(ENGINE_KEY, id).apply();
    releaseModels();
    return true;
  }

  boolean recording() { return on; }
  void stop() { on = false; }

  void releaseModels() {
    if (on) return;
    synchronized (sherpaLock) {
      if (sherpaRecognizer != null) {
        sherpaRecognizer.release();
        sherpaRecognizer = null;
      }
      loadedSherpaEngine = "";
    }
  }

  private static boolean silent(byte[] d) {
    if (d == null) return true;
    for (int i = 0; i + 1 < d.length; i += 2) {
      if (Math.abs((short) ((d[i] & 255) | (d[i + 1] << 8))) >= 200) return false;
    }
    return true;
  }

  /** partial: متن موقت هنگام صحبت؛ done: متن نهایی. */
  void start(Done partial, Done done) {
    if (on) return;
    on = true;
    final String engine = selectedEngine();
    new Thread(() -> {
      String out = "";
      try {
        int min = AudioRecord.getMinBufferSize(16000, AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT);
        if (min <= 0) min = 6400;
        AudioRecord r = new AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION, 16000,
            AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, Math.max(min, 6400));
        ByteArrayOutputStream pcm = new ByteArrayOutputStream();
        Thread live = new Thread(() -> {
          int last = 0;
          while (on) {
            try {
              Thread.sleep(500);
              byte[] d = pcm.toByteArray();
              if (d.length - last < 16000 || silent(d)) continue;
              last = d.length;
              String t = runTiny(d);
              if (on && !t.isEmpty() && !t.startsWith("!")) partial.text(t);
            } catch (Exception e) { return; }
          }
        });
        byte[] b = new byte[3200];
        try {
          r.startRecording();
          // Only TinyASR has live preview. sherpa models are decoded after Stop.
          if (TINY.equals(engine)) live.start();
          while (on && pcm.size() < 32000 * 60) {
            int n = r.read(b, 0, b.length);
            if (n <= 0) break;
            pcm.write(b, 0, n);
          }
        } finally {
          on = false;
          r.release();
        }
        if (live.isAlive()) live.join();
        byte[] data = pcm.toByteArray();
        out = silent(data) ? "!صدایی از میکروفون ضبط نشد" : run(data, engine);
      } catch (Exception e) {
        out = "!" + userMessage(e);
      }
      on = false;
      done.text(out);
    }).start();
  }

  private static String userMessage(Exception e) {
    return e.getMessage() == null ? "پردازش گفتار انجام نشد" : e.getMessage();
  }

  private File asset(String name) throws IOException {
    File f = new File(c.getFilesDir(), name);
    if (f.exists() && f.length() > 1024) return f;
    File tmp = new File(c.getFilesDir(), name + ".tmp");
    try (InputStream in = c.getAssets().open(name); OutputStream o = new FileOutputStream(tmp)) {
      byte[] b = new byte[65536];
      int n;
      while ((n = in.read(b)) > 0) o.write(b, 0, n);
    } catch (IOException e) {
      tmp.delete();
      throw e;
    }
    if (f.exists()) f.delete();
    if (!tmp.renameTo(f)) throw new IOException("آماده‌سازی مدل TinyASR انجام نشد");
    return f;
  }

  private String run(byte[] pcm, String engine) throws Exception {
    return TINY.equals(engine) ? runTiny(pcm) : runSherpa(pcm, engine);
  }

  private String runTiny(byte[] pcm) throws Exception {
    ByteBuffer h = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN);
    h.put("RIFF".getBytes()).putInt(36 + pcm.length).put("WAVEfmt ".getBytes()).putInt(16)
        .putShort((short) 1).putShort((short) 1).putInt(16000).putInt(32000)
        .putShort((short) 2).putShort((short) 16).put("data".getBytes()).putInt(pcm.length);
    File wav = File.createTempFile("rec", ".wav", c.getCacheDir());
    try (OutputStream o = new FileOutputStream(wav)) {
      o.write(h.array());
      o.write(pcm);
    }
    ProcessBuilder pb = new ProcessBuilder(c.getApplicationInfo().nativeLibraryDir + "/libasr.so",
        "-m", asset("en-fa.tzf").getPath(), "-v", asset("silero_vad.onnx").getPath(),
        "-l", "fa", wav.getPath());
    pb.redirectError(new File(c.getCacheDir(), "asr.log"));
    Process p = pb.start();
    boolean finished = false;
    try {
      ByteArrayOutputStream res = new ByteArrayOutputStream();
      try (InputStream in = p.getInputStream()) {
        byte[] b = new byte[4096];
        int n;
        while ((n = in.read(b)) > 0) res.write(b, 0, n);
      }
      int code = p.waitFor();
      finished = true;
      if (code == 0) return res.toString("UTF-8").trim();
      StringBuilder err = new StringBuilder("!کد ").append(code).append(' ');
      File log = new File(c.getCacheDir(), "asr.log");
      try (BufferedReader rd = new BufferedReader(new FileReader(log))) {
        String line;
        while ((line = rd.readLine()) != null && err.length() < 300) err.append(line).append(' ');
      }
      return err.toString();
    } finally {
      wav.delete();
      if (!finished) p.destroy();
    }
  }

  private File modelDir(String id) {
    ModelSpec spec = modelSpec(id);
    if (spec == null) throw new IllegalArgumentException("مدل نامعتبر است");
    File d = new File(c.getFilesDir(), "asr-models/" + spec.id);
    if (!d.exists() && !d.mkdirs()) throw new IllegalStateException("ساخت پوشه مدل انجام نشد");
    return d;
  }

  private static boolean validFile(File file, ModelFile spec) {
    return file.isFile() && file.length() == spec.size;
  }

  boolean modelDownloaded(String id) {
    if (TINY.equals(id)) return true;
    ModelSpec spec = modelSpec(id);
    if (spec == null) return false;
    File dir = modelDir(id);
    for (ModelFile file : spec.files) {
      if (!validFile(new File(dir, file.name), file)) return false;
    }
    return true;
  }

  boolean modelDownloading(String id) { return activeDownloads.contains(id); }

  void cancelModel(String id) {
    if (activeDownloads.contains(id)) cancelRequests.add(id);
  }

  private static final class ProgressReporter {
    private final String id;
    private final DownloadProgress callback;
    private final long total;
    private long done;
    private long fileBase;
    private int lastPercent = -1;

    ProgressReporter(String id, long total, DownloadProgress callback) {
      this.id = id;
      this.total = Math.max(total, 1);
      this.callback = callback;
    }

    void beginFile() { fileBase = done; }

    void update(long bytesInFile) {
      done = Math.min(total, fileBase + Math.max(bytesInFile, 0));
      report();
    }

    void skipped(long bytes) {
      done = Math.min(total, done + Math.max(bytes, 0));
      fileBase = done;
      report();
    }

    private void report() {
      int percent = (int) Math.min(100, done * 100 / total);
      if (percent == lastPercent && percent != 100) return;
      lastPercent = percent;
      if (callback != null) callback.progress(id, percent);
    }
  }

  private static String sha256(File file) throws Exception {
    MessageDigest digest = MessageDigest.getInstance("SHA-256");
    try (InputStream in = new BufferedInputStream(new java.io.FileInputStream(file))) {
      byte[] buffer = new byte[256 * 1024];
      int n;
      while ((n = in.read(buffer)) > 0) digest.update(buffer, 0, n);
    }
    byte[] hash = digest.digest();
    StringBuilder out = new StringBuilder(64);
    for (byte b : hash) {
      int value = b & 255;
      if (value < 16) out.append('0');
      out.append(Integer.toHexString(value));
    }
    return out.toString();
  }

  private static void verifyFile(File file, ModelFile spec) throws Exception {
    if (!validFile(file, spec)) throw new IOException("حجم فایل دانلودی کامل نیست: " + spec.name);
    if (spec.sha256 != null && !spec.sha256.equalsIgnoreCase(sha256(file))) {
      throw new IOException("بررسی یکپارچگی مدل ناموفق بود: " + spec.name);
    }
  }

  private File download(ModelFile spec, File target, String id,
                        ProgressReporter reporter) throws Exception {
    if (target.exists() && !validFile(target, spec)) target.delete();
    if (validFile(target, spec)) {
      reporter.update(spec.size);
      return target;
    }

    File tmp = new File(target.getAbsolutePath() + ".part");
    if (tmp.length() > spec.size) tmp.delete();

    // A fully downloaded but uncommitted part may be all that remains after a crash.
    if (tmp.length() == spec.size) {
      try {
        verifyFile(tmp, spec);
        target.delete();
        if (!tmp.renameTo(target)) throw new IOException("ذخیره فایل مدل انجام نشد");
        reporter.update(spec.size);
        return target;
      } catch (Exception e) {
        tmp.delete();
        throw e;
      }
    }

    long start = tmp.length();
    HttpURLConnection conn = (HttpURLConnection) new URL(spec.url).openConnection();
    conn.setConnectTimeout(20000);
    conn.setReadTimeout(60000);
    conn.setInstanceFollowRedirects(true);
    conn.setRequestProperty("User-Agent", "JavadVoiceTyper/2.1");
    if (start > 0) conn.setRequestProperty("Range", "bytes=" + start + "-");
    try {
      int code = conn.getResponseCode();
      boolean append;
      if (code == HttpURLConnection.HTTP_PARTIAL) {
        append = true;
      } else if (code == HttpURLConnection.HTTP_OK) {
        // A server may ignore Range; in that case restart this file cleanly.
        append = false;
        start = 0;
      } else {
        throw new IOException("دریافت مدل ناموفق بود؛ کد شبکه: " + code);
      }

      reporter.beginFile();
      try (InputStream raw = conn.getInputStream();
           InputStream in = new BufferedInputStream(raw, 256 * 1024);
           OutputStream out = new FileOutputStream(tmp, append)) {
        byte[] buffer = new byte[256 * 1024];
        long written = start;
        int n;
        while ((n = in.read(buffer)) != -1) {
          if (cancelRequests.contains(id)) throw new IOException("دانلود مدل لغو شد");
          out.write(buffer, 0, n);
          written += n;
          if (written > spec.size) throw new IOException("حجم فایل دریافتی بیش از حد انتظار است");
          reporter.update(written);
        }
        out.flush();
        if (written != spec.size) throw new IOException("دانلود ناقص ماند؛ دوباره تلاش کن");
      }
      try {
        verifyFile(tmp, spec);
      } catch (Exception e) {
        tmp.delete();
        throw e;
      }
      target.delete();
      if (!tmp.renameTo(target)) throw new IOException("ذخیره فایل مدل انجام نشد");
      reporter.update(spec.size);
      return target;
    } finally {
      conn.disconnect();
    }
  }

  private File[] ensureModelFiles(String id, DownloadProgress callback) throws Exception {
    ModelSpec spec = modelSpec(id);
    if (spec == null) throw new IllegalArgumentException("مدل نامعتبر است");
    File dir = modelDir(id);
    ProgressReporter reporter = new ProgressReporter(id, spec.totalSize(), callback);
    File[] files = new File[spec.files.length];
    for (int i = 0; i < spec.files.length; i++) {
      if (cancelRequests.contains(id)) throw new IOException("دانلود مدل لغو شد");
      ModelFile modelFile = spec.files[i];
      File target = new File(dir, modelFile.name);
      if (validFile(target, modelFile)) {
        reporter.skipped(modelFile.size);
      } else {
        reporter.beginFile();
        download(modelFile, target, id, reporter);
        reporter.skipped(0);
      }
      files[i] = target;
    }
    return files;
  }

  private File[] localModelFiles(String id) throws Exception {
    ModelSpec spec = modelSpec(id);
    if (spec == null) throw new IllegalArgumentException("مدل نامعتبر است");
    File dir = modelDir(id);
    File[] files = new File[spec.files.length];
    for (int i = 0; i < spec.files.length; i++) files[i] = new File(dir, spec.files[i].name);
    return files;
  }

  void downloadModel(String id, DownloadProgress progress) throws Exception {
    if (!isDownloadable(id)) throw new IllegalArgumentException("مدل نامعتبر است");
    if (!activeDownloads.add(id)) throw new IOException("دانلود این مدل از قبل آغاز شده است");
    try {
      if (on) throw new IOException("هنگام ضبط امکان دانلود مدل نیست");
      long required = modelSpec(id).totalSize() + 32L * 1024 * 1024;
      if (c.getFilesDir().getUsableSpace() < required) {
        throw new IOException("فضای خالی کافی نیست؛ مدل و فضای موقت دانلود را در نظر بگیر");
      }
      ensureModelFiles(id, progress);
      if (!modelDownloaded(id)) throw new IOException("دانلود مدل کامل نشد");
      if (progress != null) progress.progress(id, 100);
    } finally {
      activeDownloads.remove(id);
      cancelRequests.remove(id);
    }
  }

  void deleteModel(String id) throws Exception {
    if (!isDownloadable(id)) return;
    if (activeDownloads.contains(id)) throw new IOException("قبل از حذف، دانلود را لغو کن");
    if (on && id.equals(selectedEngine())) throw new IOException("هنگام ضبط امکان حذف مدل نیست");
    synchronized (sherpaLock) {
      if (id.equals(loadedSherpaEngine)) {
        if (sherpaRecognizer != null) {
          sherpaRecognizer.release();
          sherpaRecognizer = null;
        }
        loadedSherpaEngine = "";
      }
    }
    deleteTree(modelDir(id));
    if (id.equals(selectedEngine())) {
      c.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit().putString(ENGINE_KEY, TINY).apply();
    }
  }

  private void deleteTree(File f) throws IOException {
    if (!f.exists()) return;
    if (f.isDirectory()) {
      File[] children = f.listFiles();
      if (children != null) for (File child : children) deleteTree(child);
    }
    if (!f.delete()) throw new IOException("حذف فایل مدل انجام نشد");
  }

  private OfflineRecognizer getSherpaRecognizer(String id, File[] files) throws Exception {
    synchronized (sherpaLock) {
      if (sherpaRecognizer != null && id.equals(loadedSherpaEngine)) return sherpaRecognizer;
      if (sherpaRecognizer != null) {
        sherpaRecognizer.release();
        sherpaRecognizer = null;
      }
      loadedSherpaEngine = "";
      // JitPack v1.13.5 exposes the Kotlin data-class API, not the separate
      // Java builder API found in sherpa-onnx/java-api.
      OfflineModelConfig mb = new OfflineModelConfig();
      mb.setTokens(files[files.length - 1].getAbsolutePath());
      mb.setNumThreads(Math.max(2, Math.min(4, Runtime.getRuntime().availableProcessors() / 2)));
      mb.setDebug(false);
      OfflineRecognizerConfig config = new OfflineRecognizerConfig();
      config.setDecodingMethod("greedy_search");

      if (KOOCHIK.equals(id)) {
        OfflineNemoEncDecCtcModelConfig nemo = new OfflineNemoEncDecCtcModelConfig();
        nemo.setModel(files[0].getAbsolutePath());
        mb.setNemo(nemo);
      } else if (RIZEH.equals(id)) {
        OfflineTransducerModelConfig transducer = new OfflineTransducerModelConfig();
        transducer.setEncoder(files[0].getAbsolutePath());
        transducer.setDecoder(files[1].getAbsolutePath());
        transducer.setJoiner(files[2].getAbsolutePath());
        mb.setTransducer(transducer);
        config.setDecodingMethod("modified_beam_search");
        config.setMaxActivePaths(4);
      } else if (WHISPER.equals(id)) {
        OfflineWhisperModelConfig whisper = new OfflineWhisperModelConfig();
        whisper.setEncoder(files[0].getAbsolutePath());
        whisper.setDecoder(files[1].getAbsolutePath());
        whisper.setLanguage("fa");
        whisper.setTask("transcribe");
        whisper.setTailPaddings(1000);
        mb.setWhisper(whisper);
      } else {
        throw new IllegalArgumentException("مدل نامعتبر است");
      }

      config.setModelConfig(mb);
      sherpaRecognizer = new OfflineRecognizer(null, config);
      loadedSherpaEngine = id;
      return sherpaRecognizer;
    }
  }

  private String runSherpa(byte[] pcm, String id) throws Exception {
    if (!modelDownloaded(id)) throw new IOException("ابتدا از تنظیمات، مدل را دانلود کن");
    File[] files = localModelFiles(id);
    OfflineRecognizer recognizer = getSherpaRecognizer(id, files);
    if (!WHISPER.equals(id)) return decode(recognizer, pcm);

    // Whisper uses 30-second windows. Split at 28 seconds and add one second
    // of silence so that the last word of every segment is not dropped.
    int chunkSize = 16000 * 2 * 28;
    int padding = 16000 * 2;
    StringBuilder out = new StringBuilder();
    for (int offset = 0; offset < pcm.length; offset += chunkSize) {
      int length = Math.min(chunkSize, pcm.length - offset);
      byte[] chunk = Arrays.copyOf(pcm, offset + length);
      byte[] padded = Arrays.copyOf(chunk, chunk.length + padding);
      String text = decode(recognizer, padded);
      if (!text.isEmpty()) {
        if (out.length() > 0) out.append(' ');
        out.append(text);
      }
    }
    return out.toString();
  }

  private String decode(OfflineRecognizer recognizer, byte[] pcm) throws Exception {
    float[] samples = new float[pcm.length / 2];
    ByteBuffer bb = ByteBuffer.wrap(pcm).order(ByteOrder.LITTLE_ENDIAN);
    for (int i = 0; i < samples.length; i++) samples[i] = bb.getShort() / 32768.0f;
    OfflineStream stream = recognizer.createStream();
    try {
      stream.acceptWaveform(samples, 16000);
      recognizer.decode(stream);
      return recognizer.getResult(stream).getText().trim();
    } finally {
      stream.release();
    }
  }
}
