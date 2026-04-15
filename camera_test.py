import cv2

print("Camera khol raha hai...")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Camera nahi mili!")
else:
    print("Camera mil gayi! Screen pe dekho.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Frame nahi aa raha")
        break

    cv2.putText(frame, "Smart Intelligent Guard", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("SIG - Camera Test", frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Camera band ho gayi.")