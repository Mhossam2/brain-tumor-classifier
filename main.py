import cv2
import numpy as np
import matplotlib.pyplot as plt
imgggggg = "image.png"
img = cv2.imread(imgggggg, 0)
clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8,8))
equ = cv2.equalizeHist(img)
enhanced = clahe.apply(img)
# enhanced = clahe.apply(img)

# Create figure with subplots for images and histograms
fig, axes = plt.subplots(2, 3, figsize=(12, 10))

# Display images in first row
axes[0, 0].imshow(img, cmap='gray')
axes[0, 0].set_title('Original Image')
axes[0, 0].axis('off')

axes[0, 1].imshow(equ, cmap='gray')
axes[0, 1].set_title('Histogram Equalized')
axes[0, 1].axis('off')

axes[0, 2].imshow(enhanced, cmap='gray')
axes[0, 2].set_title('CLAHE Enhanced')
axes[0, 2].axis('off')

# Display histograms in second row
axes[1, 0].hist(img.ravel(), 256, [0, 256], color='blue', alpha=0.7)
axes[1, 0].set_title('Original Histogram')
axes[1, 0].set_xlabel('Pixel Intensity')
axes[1, 0].set_ylabel('Frequency')

axes[1, 1].hist(equ.ravel(), 256, [0, 256], color='green', alpha=0.7)
axes[1, 1].set_title('Equalized Histogram')
axes[1, 1].set_xlabel('Pixel Intensity')
axes[1, 1].set_ylabel('Frequency')

axes[1, 2].hist(enhanced.ravel(), 256, [0, 256], color='red', alpha=0.7)
axes[1, 2].set_title('CLAHE Histogram')
axes[1, 2].set_xlabel('Pixel Intensity')
axes[1, 2].set_ylabel('Frequency')

plt.tight_layout()
plt.show()

cv2.imwrite("hist.png", equ)
cv2.imwrite("clahe_enhanced.png", enhanced)
