from pathlib import Path
from itertools import batched
import json

def convert_7_bit(byte: int):
    return (byte << 1) & 0xff

def set_bit_visible(byte: int):
    return byte | 0x01

def wrap_byte(byte: int):
    return ((byte+128) % 256) - 128


last_one = 0
last_two = 0
video = json.loads(Path('data.json').read_text())

# channel[points[point]]
output_stage_one: list[list[int]] = [[],[]]
for frame_index, frame in enumerate(video):
    for contour_index, contour in enumerate(frame):
        for point_index, point in enumerate(contour):
            output_one = convert_7_bit(point[0])
            output_two = convert_7_bit(point[1])
            # try to get rid of the hop lines between contours
            if point_index == 0:
                output_stage_one[0].append(wrap_byte(last_one))
                output_stage_one[1].append(wrap_byte(last_two))  
                output_stage_one[0].append(wrap_byte(set_bit_visible(output_one)))
                output_stage_one[1].append(wrap_byte(output_two))
            else:
                # draw main line of the contour
                output_stage_one[0].append(wrap_byte(set_bit_visible(output_one)))
                output_stage_one[1].append(wrap_byte(output_two))
            last_one = output_one
            last_two = output_two
            
            # if at the end of a contour close the contour since cv2 doesnt auto close them
            if point_index+1 == len(contour):
                output_stage_one[0].append(wrap_byte(set_bit_visible(convert_7_bit(contour[0][0]))))
                output_stage_one[1].append(wrap_byte(convert_7_bit(contour[0][1])))
                
                last_one = convert_7_bit(contour[0][0])
                last_two = convert_7_bit(contour[0][1])
                if contour_index+1 == len(frame):
                    output_stage_one[0].append(wrap_byte(last_one))
                    output_stage_one[1].append(wrap_byte(set_bit_visible(last_two)))

                    
            
output_stage_two: list[list[list[int]]] = [[],[]]
for c_index, channel in enumerate(output_stage_one):
    for points in batched(channel, 16):
        listed = list(points)
        output_stage_two[c_index].append(listed + [0] * (16-len(listed)))


Path('output.json').write_text(json.dumps(output_stage_two, indent=4))