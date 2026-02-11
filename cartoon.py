import cv2
import numpy as np
import matplotlib.pyplot as plt

# Read image
img = cv2.imread("image.jpg")

# ---------------------------
# Step 1: Edge Detection
# ---------------------------

# Convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Blur to remove noise
gray_blur = cv2.medianBlur(gray, 5)

# Detect edges
edges = cv2.adaptiveThreshold(
    gray_blur,
    255,
    cv2.ADAPTIVE_THRESH_MEAN_C,
    cv2.THRESH_BINARY,
    9,
    9
)

# ---------------------------
# Step 2: Color Reduction (K-Means)
# ---------------------------

# Convert BGR to RGB
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Reshape image
pixel_values = img_rgb.reshape((-1, 3))
pixel_values = np.float32(pixel_values)

# Number of colors
k = 8

# K-Means criteria
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)

# Apply K-Means
_, labels, centers = cv2.kmeans(
    pixel_values,
    k,
    None,
    criteria,
    10,
    cv2.KMEANS_RANDOM_CENTERS
)

centers = np.uint8(centers)
segmented_image = centers[labels.flatten()]
segmented_image = segmented_image.reshape(img_rgb.shape)

# ---------------------------
# Step 3: Combine Edges + Colors
# ---------------------------

# Convert edges to color
edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)

# Combine using bitwise AND
cartoon = cv2.bitwise_and(segmented_image, edges_colored)

# ---------------------------
# Show Final Cartoon
# ---------------------------

plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.imshow(img_rgb)
plt.title("Original")
plt.axis("off")

plt.subplot(1,2,2)
plt.imshow(cartoon)
plt.title("Cartoon Image")
plt.axis("off")

plt.show()
