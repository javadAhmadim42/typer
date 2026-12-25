package ir.javad.typer;
import android.accessibilityservice.AccessibilityService;
import android.graphics.*;
import android.graphics.drawable.GradientDrawable;
import android.os.*;
import android.view.*;
import android.view.accessibility.*;
import android.widget.*;

/** میکروفون شناور: فقط وقتی صفحه‌کلید باز است دیده می‌شود */
public class Mic extends AccessibilityService {
  private ImageView v;
  private WindowManager wm;
  private WindowManager.LayoutParams lp;
  private Asr asr;
  private boolean shown, busy;
  private final Handler ui = new Handler(Looper.getMainLooper());

  @Override protected void onServiceConnected() {
    wm = (WindowManager) getSystemService(WINDOW_SERVICE);
    asr = new Asr(this);
    float d = getResources().getDisplayMetrics().density;
    v = new ImageView(this);
    v.setScaleType(ImageView.ScaleType.CENTER);
    paint(false);
    lp = new WindowManager.LayoutParams((int)(38*d), (int)(38*d),
        WindowManager.LayoutParams.TYPE_ACCESSIBILITY_OVERLAY,
        WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE, PixelFormat.TRANSLUCENT);
    lp.gravity = Gravity.TOP | Gravity.LEFT;
    lp.x = getSharedPreferences("p", 0).getInt("x", 0);
    lp.y = getSharedPreferences("p", 0).getInt("y", (int)(280*d));
    v.setOnTouchListener(new View.OnTouchListener() {
      float sx, sy; int ox, oy; boolean moved;
      public boolean onTouch(View view, MotionEvent e) {
        if (e.getAction() == MotionEvent.ACTION_DOWN) { sx = e.getRawX(); sy = e.getRawY(); ox = lp.x; oy = lp.y; moved = false; }
        else if (e.getAction() == MotionEvent.ACTION_MOVE) {
          float dx = e.getRawX() - sx, dy = e.getRawY() - sy;
          if (Math.hypot(dx, dy) > 12*d) moved = true;
          if (moved) { lp.x = ox + (int)dx; lp.y = oy + (int)dy; wm.updateViewLayout(v, lp); }
        } else if (e.getAction() == MotionEvent.ACTION_UP) {
          if (moved) getSharedPreferences("p", 0).edit().putInt("x", lp.x).putInt("y", lp.y).apply();
          else tap();
        }
        return true;
      }
    });
    update();
  }

  private void paint(boolean rec) {
    float d = getResources().getDisplayMetrics().density;
    GradientDrawable g = new GradientDrawable();
    g.setShape(GradientDrawable.OVAL);
    g.setColor(rec ? 0xFFE8F0FE : 0xF2ECEFF1);
    if (rec) g.setStroke((int)(2*d), 0xFF0B57D0);
    v.setBackground(g);
    v.setImageResource(R.drawable.mic_icon);
    v.setColorFilter(rec ? 0xFF0B57D0 : 0xFF45494E);
    v.setElevation(6);
  }

  private AccessibilityNodeInfo target;
  private String before = "", after = "";
  private String last;          // آخرین متنی که در کادر دیده یا نوشته‌ایم
  private boolean cancelled;    // کاربر متن را پاک یا ارسال کرده

  private void tap() {
    if (asr.recording()) { asr.stop(); return; }
    if (busy) return;
    if (checkSelfPermission(android.Manifest.permission.RECORD_AUDIO) != 0) {
      Toast.makeText(this, "اول برنامه را باز کن و اجازه‌ی میکروفون بده", Toast.LENGTH_LONG).show(); return;
    }
    if (!prepare()) return;
    busy = true;
    paint(true);
    asr.start(p -> ui.post(() -> write(p)), t -> ui.post(() -> {
      busy = false;
      if (v == null) return;
      paint(false);
      if (!cancelled && !t.startsWith("!") && !t.isEmpty() && write(t)) { update(); return; }
      if (cancelled) { update(); return; }
      if (t.startsWith("!")) Toast.makeText(this, t.substring(1), Toast.LENGTH_LONG).show();
      else if (t.isEmpty()) Toast.makeText(this, "چیزی تشخیص داده نشد", Toast.LENGTH_SHORT).show();
      else if (!cancelled) keep(t);
      update();
    }));
  }

  /** متن قبلی کادر و جای مکان‌نما را نگه می‌دارد */
  private boolean prepare() {
    AccessibilityNodeInfo n = findFocus(AccessibilityNodeInfo.FOCUS_INPUT);
    if (n == null && getRootInActiveWindow() != null) n = getRootInActiveWindow().findFocus(AccessibilityNodeInfo.FOCUS_INPUT);
    target = null;
    cancelled = false;
    last = null;
    if (n != null && n.isPassword()) return false;
    if (n == null || !n.isEditable()) return true;
    CharSequence c = n.getText();
    String old = c == null || n.isShowingHintText() ? "" : c.toString();
    int a = n.getTextSelectionStart(), b = n.getTextSelectionEnd();
    if (a < 0 || b < 0 || a > old.length() || b > old.length()) a = b = old.length();
    before = old.substring(0, Math.min(a, b));
    after = old.substring(Math.max(a, b));
    if (!before.isEmpty() && !Character.isWhitespace(before.charAt(before.length() - 1))) before += " ";
    target = n;
    last = old;
    return true;
  }

  private void cancel() {
    cancelled = true;
    asr.stop();
  }

  private boolean write(String t) {
    if (target == null || cancelled) return false;
    if (!target.refresh()) { cancel(); return false; }
    CharSequence now = target.getText();
    String cur = now == null || target.isShowingHintText() ? "" : now.toString();
    if (!cur.equals(last)) { cancel(); return false; }
    Bundle args = new Bundle();
    args.putCharSequence(AccessibilityNodeInfo.ACTION_ARGUMENT_SET_TEXT_CHARSEQUENCE, before + t + after);
    if (!target.performAction(AccessibilityNodeInfo.ACTION_SET_TEXT, args)) return false;
    Bundle sel = new Bundle();
    sel.putInt(AccessibilityNodeInfo.ACTION_ARGUMENT_SELECTION_START_INT, before.length() + t.length());
    sel.putInt(AccessibilityNodeInfo.ACTION_ARGUMENT_SELECTION_END_INT, before.length() + t.length());
    target.performAction(AccessibilityNodeInfo.ACTION_SET_SELECTION, sel);
    last = before + t + after;
    return true;
  }

  private void keep(String t) {
    ((android.content.ClipboardManager) getSystemService(CLIPBOARD_SERVICE)).setPrimaryClip(android.content.ClipData.newPlainText("text", t));
    Toast.makeText(this, "کادر متن پیدا نشد؛ متن کپی شد، جای‌گذاری کن", Toast.LENGTH_LONG).show();
  }

  private void update() {
    if (v == null) return;
    boolean kb = false;
    for (AccessibilityWindowInfo i : getWindows()) if (i.getType() == AccessibilityWindowInfo.TYPE_INPUT_METHOD) kb = true;
    AccessibilityNodeInfo root = getRootInActiveWindow();
    if (root != null && getPackageName().contentEquals(root.getPackageName() == null ? "" : root.getPackageName())) kb = false;
    if (kb && !shown) { wm.addView(v, lp); shown = true; }
    else if (!kb && shown) { asr.stop(); wm.removeView(v); shown = false; }
  }
  @Override public void onAccessibilityEvent(AccessibilityEvent e) { update(); }
  @Override public void onInterrupt() { }
  @Override public void onDestroy() {
    if (asr != null) asr.stop();
    if (shown) wm.removeView(v);
    shown = false; v = null;
    super.onDestroy();
  }
}
