import cv2
import mediapipe as mp
import asyncio
import websockets
import json
import base64
import math

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Open Windows webcam
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

if not cap.isOpened():
    print("ERROR: Webcam could not be opened.")
    hands.close()
    raise SystemExit

print("Webcam opened successfully!")


def distance(a, b):
    return math.sqrt(
        (a.x - b.x) ** 2 +
        (a.y - b.y) ** 2
    )


async def send_data(websocket):

    print("Browser connected!")

    try:
        while True:

            success, frame = cap.read()

            if not success:
                print("Camera frame read failed. Stopping.")
                break

            frame = cv2.flip(frame, 1)

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            result = hands.process(rgb)

            data = {
                "x": 0.5,
                "y": 0.5,
                "gesture": "none",
                "frame": ""
            }

            if result.multi_hand_landmarks:

                hand = result.multi_hand_landmarks[0]
                lm = hand.landmark

                mp_draw.draw_landmarks(
                    frame,
                    hand,
                    mp_hands.HAND_CONNECTIONS
                )

                data["x"] = lm[8].x
                data["y"] = lm[8].y

                pinch = distance(lm[4], lm[8])

                fingers_open = (
                    lm[8].y < lm[6].y and
                    lm[12].y < lm[10].y and
                    lm[16].y < lm[14].y and
                    lm[20].y < lm[18].y
                )

                fingers_closed = (
                    lm[8].y > lm[6].y and
                    lm[12].y > lm[10].y and
                    lm[16].y > lm[14].y and
                    lm[20].y > lm[18].y
                )

                if pinch < 0.055:
                    data["gesture"] = "pinch"

                elif fingers_open:
                    data["gesture"] = "open"

                elif fingers_closed:
                    data["gesture"] = "fist"

            # Convert webcam frame to JPEG
            success, buffer = cv2.imencode(
                ".jpg",
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, 60]
            )

            if not success:
                continue

            data["frame"] = base64.b64encode(
                buffer
            ).decode("utf-8")

            # Send data to browser
            await websocket.send(json.dumps(data))

            await asyncio.sleep(0.05)

    except websockets.exceptions.ConnectionClosed:
        print("Browser disconnected.")

    finally:
        print("Connection ended.")


async def main():

    async with websockets.serve(
        send_data,
        "127.0.0.1",
        9000,
        max_size=2**22
    ):

        print("Gesture Galaxy backend running!")
        print("WebSocket: ws://127.0.0.1:9000")

        await asyncio.Future()


try:
    asyncio.run(main())

except KeyboardInterrupt:
    print("Backend stopped.")

finally:
    cap.release()
    hands.close()
    cv2.destroyAllWindows()
