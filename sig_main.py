import cv2
from ultralytics import YOLO
import time
import datetime
import os
import django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'sig_dashboard.settings')
django.setup()

from alerts.models import Alert

print("Smart Intelligent Guard starting...")

# ============================================================
# DUAL MODEL SETUP
# model_general  → yolov8n.pt  → Person, bag, bottle detect
# model_shoplift → best.pt     → Shoplifting specifically
# ============================================================
model_general  = YOLO('yolov8n.pt')   # Loitering, eating, trial room
model_shoplift = YOLO('best.pt')      # Tera trained shoplifting model

print("✅ Both models loaded!")
print("   - yolov8n.pt  → General surveillance")
print("   - best.pt     → Shoplifting detection")

cap = cv2.VideoCapture(0)

os.makedirs("logs",        exist_ok=True)
os.makedirs("screenshots", exist_ok=True)

log_file = f"logs/alerts_{datetime.date.today()}.txt"

# ── Timers ──
person_timer    = {}
bag_timer       = {}
trial_timer     = {}
crouch_timer    = {}
alert_count     = 0
last_alert_saved = {}

# ── Thresholds ──
LOITER_TIME          = 10
BAG_ALERT_TIME       = 5
TRIAL_ROOM_TIME      = 15
CROUCH_TIME          = 4
SHOPLIFTING_CONF     = 0.45   # best.pt ka confidence threshold
TRIAL_ZONE_X         = 400


# ════════════════════════════════════════════════════════════
def save_alert(alert_type, confidence, frame):
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    screenshot_name = (
        f"screenshots/{alert_type.replace(' ', '_')}_"
        f"{datetime.datetime.now().strftime('%H-%M-%S')}.jpg"
    )
    cv2.imwrite(screenshot_name, frame)
    Alert.objects.create(
        alert_type=alert_type,
        confidence=confidence * 100,
        screenshot=screenshot_name
    )
    line = f"{now} | {alert_type} | Confidence: {confidence:.0%}\n"
    with open(log_file, "a") as f:
        f.write(line)
    print(f"🚨 ALERT SAVED: {line.strip()}")


def should_alert(alert_key, cooldown=5):
    now = time.time()
    if alert_key not in last_alert_saved:
        last_alert_saved[alert_key] = 0
    if now - last_alert_saved[alert_key] > cooldown:
        last_alert_saved[alert_key] = now
        return True
    return False
# ════════════════════════════════════════════════════════════


while True:
    ret, frame = cap.read()
    if not ret:
        break

    current_time = time.time()

    # ──────────────────────────────────────────────────────
    # MODEL 1 — General surveillance (yolov8n)
    # Detects: person, bag, bottle/cup/bowl
    # ──────────────────────────────────────────────────────
    results_general = model_general(frame, verbose=False)

    person_found  = False
    bag_found     = False
    bottle_found  = False
    person_conf   = 0
    person_center_x = 0
    person_height   = 0

    for result in results_general:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            label  = model_general.names[cls_id]
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # ── PERSON ──
            if label == 'person' and conf > 0.50:
                person_found    = True
                person_conf     = conf
                person_center_x = (x1 + x2) // 2
                person_height   = y2 - y1

                # Loitering timer
                if 'person_1' not in person_timer:
                    person_timer['person_1'] = current_time
                time_in_frame = current_time - person_timer['person_1']

                if time_in_frame < 5:
                    color  = (0, 255, 0)
                    status = "Normal"
                elif time_in_frame < LOITER_TIME:
                    color  = (0, 165, 255)
                    status = "Watching..."
                else:
                    color  = (0, 0, 255)
                    status = "LOITERING!"
                    if should_alert('loiter'):
                        save_alert("Loitering Detected", conf, frame)
                        alert_count += 1

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{status} {time_in_frame:.0f}s",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                # ── TRIAL ROOM ZONE ──
                if person_center_x > TRIAL_ZONE_X:
                    if 'trial' not in trial_timer:
                        trial_timer['trial'] = current_time
                    trial_time = current_time - trial_timer['trial']
                    cv2.line(frame,
                             (TRIAL_ZONE_X, 0),
                             (TRIAL_ZONE_X, frame.shape[0]),
                             (255, 0, 255), 2)
                    cv2.putText(frame, "TRIAL ROOM ZONE",
                                (TRIAL_ZONE_X + 5, 20),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
                    if trial_time > TRIAL_ROOM_TIME:
                        cv2.putText(frame,
                                    f"!! TRIAL ROOM ALERT {trial_time:.0f}s !!",
                                    (10, 140),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
                        if should_alert('trial'):
                            save_alert("Trial Room — Too Long", conf, frame)
                            alert_count += 1
                else:
                    trial_timer = {}

                # ── TAG REMOVAL / CROUCHING ──
                person_ratio = person_height / frame.shape[0]
                if 0.10 < person_ratio < 0.35:
                    if 'crouch' not in crouch_timer:
                        crouch_timer['crouch'] = current_time
                    crouch_time = current_time - crouch_timer['crouch']
                    if crouch_time > CROUCH_TIME:
                        cv2.putText(frame,
                                    f"!! TAG REMOVAL ALERT {crouch_time:.0f}s !!",
                                    (10, 170),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                        if should_alert('crouch'):
                            save_alert("Tag Removal Suspicious", conf, frame)
                            alert_count += 1
                else:
                    crouch_timer = {}

            # ── BAG ──
            elif label in ['backpack', 'handbag', 'suitcase']:
                bag_found = True
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(frame, f"Bag {conf:.0%}",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

            # ── FOOD / DRINK ──
            elif label in ['bottle', 'cup', 'bowl']:
                bottle_found = True
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.putText(frame, f"Food/Drink {conf:.0%}",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # BAG + PERSON = CONCEALMENT
    if person_found and bag_found:
        if 'bag_person' not in bag_timer:
            bag_timer['bag_person'] = current_time
        if current_time - bag_timer['bag_person'] > BAG_ALERT_TIME:
            cv2.putText(frame, "!! BAG CONCEALMENT ALERT !!",
                        (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            if should_alert('bag'):
                save_alert("Bag Concealment Suspicious", person_conf, frame)
                alert_count += 1
    else:
        bag_timer = {}

    # FOOD + PERSON = EATING
    if person_found and bottle_found:
        cv2.putText(frame, "!! EATING IN STORE !!",
                    (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        if should_alert('eating'):
            save_alert("In-Store Eating Detected", person_conf, frame)
            alert_count += 1

    if not person_found:
        person_timer = {}
        bag_timer    = {}
        trial_timer  = {}
        crouch_timer = {}

    # ──────────────────────────────────────────────────────
    # MODEL 2 — Shoplifting detection (tera best.pt)
    # Runs on every frame alongside model_general
    # ──────────────────────────────────────────────────────
    results_shoplift = model_shoplift(frame, verbose=False)

    for result in results_shoplift:
        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf   = float(box.conf[0])
            label  = model_shoplift.names[cls_id]
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if label == 'shoplifting' and conf >= SHOPLIFTING_CONF:
                # Bold red box for shoplifting
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                cv2.putText(frame,
                            f"🚨 SHOPLIFTING {conf:.0%}",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

                # Red border flash on full screen
                cv2.rectangle(frame,
                              (0, 0),
                              (frame.shape[1], frame.shape[0]),
                              (0, 0, 255), 8)

                if should_alert('shoplifting', cooldown=3):
                    save_alert("Shoplifting Detected", conf, frame)
                    alert_count += 1

            elif label == 'normal':
                # Subtle green label — no alert
                cv2.putText(frame, f"Normal {conf:.0%}",
                            (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # ── TOP BAR ──
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 50), (0, 0, 0), -1)
    cv2.putText(frame,
                f"Smart Intelligent Guard  |  Alerts: {alert_count}  |  DUAL MODEL",
                (10, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("SIG - Smart Intelligent Guard", frame)

    if cv2.waitKey(1) == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()
print(f"\n✅ Session complete! Total alerts: {alert_count}")
print(f"📄 Log: {log_file}")