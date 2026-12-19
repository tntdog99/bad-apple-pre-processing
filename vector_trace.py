from pathlib import Path
import argparse
import cv2
import json
import numpy as np
output = []
parser = argparse.ArgumentParser(description='makes a vector trace file from a grayscale video')
parser.add_argument('--file', '-f',type=Path, required=True)
parser.add_argument('--output', '-o',type=Path, required=True)
parser.add_argument('-s', '--show', action='store_true')
parser.add_argument('-c', '--canny', action='store_true')
parser.add_argument('--blur_size', type=int, default=5)
parser.add_argument('--blur', type=float, default=1.4)

threshold = 70


args = parser.parse_args()
input_file = cv2.VideoCapture(args.file)
if not input_file.isOpened():
    print("Error: Could not open video file.")
    exit()
    
scale = 127 / max(int(input_file.get(cv2.CAP_PROP_FRAME_WIDTH)), int(input_file.get(cv2.CAP_PROP_FRAME_HEIGHT)))

while True:
    ret, frame = input_file.read()

    if not ret:
        break
    
    lines_image = None
    if args.canny:
        blur = cv2.GaussianBlur(frame, (args.blur_size, args.blur_size), args.blur)
        lines_image = cv2.Canny(blur, threshold1=threshold, threshold2=threshold*2)
    else:
        grayscale = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, lines_image = cv2.threshold(grayscale, 127, 255, cv2.THRESH_BINARY)
    
    
    contours, hierarchy = cv2.findContours(cv2.rotate(lines_image, cv2.ROTATE_90_CLOCKWISE), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    
    
    #print(contours)
    # edge detection
    # path
    # snap to points, maybe needed
    # output.append([(cv2.approxPolyDP(contour, 2, True).reshape(-1, 2) * scale).round().astype(int).tolist() for contour in contours])
    
    contours = [contour for contour in contours if cv2.contourArea(contour) > 0]
    
    output.append([cv2.approxPolyDP((contour * scale).round().astype(np.int32), 2, True).round().astype(int).reshape(-1, 2).tolist() for contour in contours])

    if args.show:
        cv2.drawContours(frame,contours,-1,(0,255,0),3)
        cv2.imshow("Window Title", frame)
        cv2.waitKey(0)
    
args.output.write_text(json.dumps(output, indent=4))
input_file.release()
cv2.destroyAllWindows()