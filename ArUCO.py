import cv2
import numpy as np
from pathlib import Path

# ---------- Paths ----------
script_dir = Path(__file__).parent
image_path = script_dir / "Room_Images" / "20221115_113319.jpg"
overlay_path = script_dir / "christmas_party_image.png"

# ---------- Load images ----------
frame = cv2.imread(str(image_path))
overlay = cv2.imread(str(overlay_path))

if frame is None:
    raise FileNotFoundError(f"Could not load image: {image_path}")
if overlay is None:
    raise FileNotFoundError(f"Could not load overlay image: {overlay_path}")

h_ol, w_ol = overlay.shape[:2]

# ---------- ArUco setup ----------
# ---------- Targeted 6x6 Search ----------
# These are the 4 standard 6x6 ArUco dictionaries
six_by_six_dicts = [
    cv2.aruco.DICT_6X6_50,
    cv2.aruco.DICT_6X6_100,
    cv2.aruco.DICT_6X6_250,
    cv2.aruco.DICT_6X6_1000
]

ids = None
corners = None
aruco_params = cv2.aruco.DetectorParameters()

for dict_id in six_by_six_dicts:
    aruco_dict = cv2.aruco.getPredefinedDictionary(dict_id)
    detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)
    corners, ids, _ = detector.detectMarkers(frame)
    
    if ids is not None:
        print(f"Success! Detected using DICT_6X6 variant: {dict_id}")
        break
    else:
        print("ID is NONE")

detector = cv2.aruco.ArucoDetector(aruco_dict, aruco_params)

# ---------- Detect markers ----------
corners, ids, _ = detector.detectMarkers(frame)

aruco_size = 500        # Physical Size (mm)
a = aruco_size/2

if ids is not None:
    for i in range(len(ids)):
        pts_dst = corners[i].reshape(4, 2)
        # pts_dst = np.array(corners[i], dtype="float32")

        pts_src = np.array([
            [w_ol/2-a, h_ol/2-a],
            [w_ol/2+a, h_ol/2-a],
            [w_ol/2+a, h_ol/2+a],
            [w_ol/2-a, h_ol/2+a]
        ], dtype="float32")

        # pts_src = np.float32([
        #     [0, 0],
        #     [w_ol, 0],
        #     [w_ol, h_ol],
        #     [0, h_ol]
        # ])

        # Perspective transform
        matrix = cv2.getPerspectiveTransform(pts_src, pts_dst)
        warped = cv2.warpPerspective(
            overlay,
            matrix,
            (frame.shape[1], frame.shape[0])
        )

        # Masking
        # mask = np.zeros((frame.shape[0], frame.shape[1]), dtype=np.uint8)
        # cv2.fillConvexPoly(mask, pts_dst.astype(int), 255)
        # mask_inv = cv2.bitwise_not(mask)

        # bg = cv2.bitwise_and(frame, frame, mask=mask_inv)
        # fg = cv2.bitwise_and(warped, warped, mask=mask)

        # 5. Create a DYNAMIC MASK (This is the fix!)
        # Instead of masking just the ArUco square, we mask everything that isn't black
        # in the warped image. This allows the 'missing parts' to show on the wall.
        warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(warped_gray, 1, 255, cv2.THRESH_BINARY)
        mask_inv = cv2.bitwise_not(mask)

        # 6. Blend the images
        # mask_inv removes the area on the wall where the poster will go
        bg = cv2.bitwise_and(frame, frame, mask=mask_inv)
        # mask keeps only the projected poster (including the parts outside the marker)
        fg = cv2.bitwise_and(warped, warped, mask=mask)

        frame = cv2.add(bg, fg)

else:
    print("No ArUco marker detected.")

# ---------- Resize ONLY for display ----------
def resize_for_display(image, max_width=1200, max_height=800):
    h, w = image.shape[:2]
    scale = min(max_width / w, max_height / h, 1.0)
    return cv2.resize(image, (int(w * scale), int(h * scale)))

display = resize_for_display(frame)

# ---------- Show result ----------
cv2.imshow("ArUco Overlay", display)
cv2.waitKey(0)
cv2.destroyAllWindows()
