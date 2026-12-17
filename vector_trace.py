from pathlib import Path
import argparse
import cv2
import json
output = []
parser = argparse.ArgumentParser(description='makes a vector trace file from a grayscale video')
parser.add_argument('--file', '-f',type=Path, required=True)
parser.add_argument('--output', '-o',type=Path, required=True)

args = parser.parse_args()
input_file = cv2.VideoCapture(args.file)
if not input_file.isOpened():
    print("Error: Could not open video file.")
    exit()
    
    
while True:
    ret, frame = input_file.read()

    if not ret:
        break
    
    grayscale = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, binary_image = cv2.threshold(grayscale, 127, 255, cv2.THRESH_BINARY)
    
    contours, hierarchy = cv2.findContours(binary_image, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
 
    
    #print(contours)
    # edge detection
    # path
    # snap to points, maybe needed
    
    output.append([cv2.approxPolyDP(contour,2,True).reshape(-1,2).tolist() for contour in contours])
    
    # cv2.drawContours(frame,contours,-1,(0,255,0),3)
    # cv2.imshow("Window Title", frame)
    # cv2.waitKey(0)
    
args.output.write_text(json.dumps(output, indent=4))
input_file.release()
cv2.destroyAllWindows()