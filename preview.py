import cv2, os, time

cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

out = os.path.expanduser('~/test.jpg')
tmp = os.path.expanduser('~/.test_tmp.jpg')
last = 0
while True:
    ok, frame = cap.read()
    if not ok:
        print('frame read failed'); break
    if time.time() - last > 1.0:          # 1초마다 최신 프레임 저장
        cv2.imwrite(tmp, frame); os.replace(tmp, out)
        last = time.time()
    cv2.imshow('Live Camera (q: quit)', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release(); cv2.destroyAllWindows()
