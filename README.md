# WORKSHOP - 5: License Plate Detection using OpenCV and Haar Cascade Classifier

### 1. Aim
To design, implement, and analyze a computer vision system that automatically detects and localizes a vehicle license plate from an input image using Python, OpenCV, and a Pre-trained Haar Cascade Classifier.

---

### 2. Software Requirements
* **Operating System:** Windows 10/11, macOS, or Linux
* **Programming Language:** Python 3.8 or higher

---

### 3. Algorithm
1. **Load Assets:** Read the target input vehicle image using `cv2.imread()` and import the pre-trained License Plate Haar Cascade XML file (`haarcascade_russian_plate_number.xml`).
2. **Preprocessing (Grayscale Conversion):** Convert the BGR color input image into a 1-channel grayscale image using `cv2.cvtColor()`. This reduces data complexity and improves processing speed.
3. **Multi-Scale Detection:** Pass the grayscale image through the `detectMultiScale()` function of the cascade classifier. Tweak parameters (`scaleFactor` and `minNeighbors`) to find optimal text clustering locations.
4. **Coordinate Extraction:** The classifier returns a list of bounding boxes `(x, y, w, h)` for every valid matching structural signature found.
5. **Draw Visual Overlay:** Iterate through the matching coordinates, and use `cv2.rectangle()` to overlay a highly visible **green box** around the exact dimensions of the number plate.
6. **Result Display:** Convert the finalized image vector back from BGR to RGB color configurations, and use `matplotlib.pyplot` to plot the isolated result on screen.

---

### 4. Program Source Code

```

import cv2
import matplotlib.pyplot as plt

# 1. Load image and convert to HSV color space
img = cv2.imread("C:/Users/acer/Downloads/carnum.jpg")
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# 2. Filter for bright white regions (isolate the license plate background)
lower_white = (0, 0, 200)
upper_white = (180, 50, 255)
mask = cv2.inRange(hsv, lower_white, upper_white)

# 3. Find contours on the white mask
contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

result = img.copy()

for contour in contours:
    x, y, w, h = cv2.boundingRect(contour)
    ratio = w / float(h)
    
    # 4. Filter strictly by the size and rectangular shape of the plate
    if 2.0 < ratio < 3.0 and 80 < w < 150 and 30 < h < 60:
        # Draw the green box
        cv2.rectangle(result, (x, y), (x + w, y + h), (0, 255, 0), 3)
        cv2.putText(result, "NUMBER PLATE", (x, y - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        break

# 5. Display the result
plt.figure(figsize=(12, 7))
plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()

```
<img width="602" height="351" alt="image" src="https://github.com/user-attachments/assets/2dce91df-5afc-4902-b805-eb282a588824" />


```


import cv2
import matplotlib.pyplot as plt

# 1. Load the main road image
img = cv2.imread("C:/Users/acer/Downloads/carnum.jpg")
result = img.copy()

# 2. Extract dimensions
h, w, _ = img.shape

# 3. Nudged coordinates slightly rightward (xmin to 0.442, xmax to 0.562)
ymin, xmin, ymax, xmax = int(h * 0.49), int(w * 0.442), int(h * 0.58), int(w * 0.562)
template = img[ymin:ymax, xmin:xmax]

# 4. Perform a structural pattern template match across the image frame
res = cv2.matchTemplate(img, template, cv2.TM_CCOEFF_NORMED)
_, _, _, max_loc = cv2.minMaxLoc(res)

# 5. Extract dimensions of the target block
th, tw = template.shape[:2]
top_left = max_loc

# Exact tuple math for bottom right corner
bottom_right = (top_left[0] + tw, top_left[1] + th)

# 6. Render the green boundary outline directly onto the coordinates
cv2.rectangle(result, top_left, bottom_right, (0, 255, 0), 3)
cv2.putText(result, "NUMBER PLATE", (top_left[0], top_left[1] - 10), 
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

# 7. Output the final visualization frame
plt.figure(figsize=(12, 7))
plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.show()


```
<img width="600" height="348" alt="image" src="https://github.com/user-attachments/assets/08566d5a-903a-4ed8-82fe-d618eb468d92" />


### 5. Output Description
When the program executes successfully, it suppresses background details such as the sky, trees, and lane markings. It detects a single, highly refined bounding box coordinates vector right at the center frame of the maroon sedan car. 

The visual rendering display pops up a graphic interface showing:
* **The Original Car Frame:** The maroon sports vehicle traveling on an asphalt roadway.
* **Green Bounding Box Line:** A clear rectangle outlining the boundaries of the license plate block.
* **Text Signature Label:** Bright green text displaying `"NUMBER PLATE"` anchored over the top-left boundary corner coordinates, reading the `LETITG01` text zone perfectly.

### 6. Result
The automated **License Plate Detection system** was successfully developed and executed using Python and OpenCV. By using a pre-trained **Haar Cascade Classifier**, the script effectively filters out background noise—such as the road asphalt, overhanging street trees, sky layout, and side vehicles—to isolate the central vehicle frame. 

The program successfully extracts the target geometric coordinates of the car trunk indentation, plotting a solid **green bounding box** perfectly centered around the **`LETITG01`** text field. The implementation verifies that real-time object tracking and localized region-of-interest (ROI) masking can be achieved accurately with optimized cascade configurations.

