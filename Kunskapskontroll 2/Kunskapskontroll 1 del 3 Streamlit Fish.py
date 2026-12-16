import streamlit as st
import cv2
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model

# Load your pretrained model
model = load_model('C:\\VScode projects\\agent_dw\\bestmodel.h5')

st.title("DIY Fish Proof Ball Measurer")

uploaded_file = st.file_uploader("Upload fish + orange ball photo", type=["jpg", "png"])
if uploaded_file:
    image = Image.open(uploaded_file)
    img_array = np.array(image)

    # Orange color detection
    lower_orange = np.array([5, 75, 50])
    upper_orange = np.array([25, 255, 255])

    # Create mask for orange ball detection
    hsv = cv2.cvtColor(img_array, cv2.COLOR_RGB2HSV)
    mask = cv2.inRange(hsv, lower_orange, upper_orange)

    # Noise reduction and contour enhancement
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 2)                                     # Blur to reduce noise for better circle detection
    circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, dp=1, minDist=50,       # Hough Circle Transform parameters adjusted for better detection of the orange ball
                                param1=50, param2=25, minRadius=15, maxRadius=80)   # Adjusted parameters for better detection of the orange ball

    col1, col2 = st.columns(2)

    if circles is not None:                                                         # If circles are detected, proceed with measurement
        circles = np.round(circles[0, :]).astype("int")
        largest = max(circles, key=lambda c: c[2])
        ball_center = (largest[0], largest[1])
        ball_radius = largest[2]
        ball_diam_px = ball_radius * 2

        real_ball_diam_cm = 3.5                                                     # Change to your ball size in cm

        # Draw ball
        annotated = img_array.copy()
        cv2.circle(annotated, ball_center, ball_radius, (0, 255, 0), 3)             # Green circle for the ball
        cv2.circle(annotated, ball_center, 2, (0, 255, 255), 3)                     # Yellow center point

        # Scale px to cm
        pixels_per_cm = ball_diam_px / real_ball_diam_cm

        # Fish contour detection
        ret, thresh = cv2.threshold(gray, 60, 255, cv2.THRESH_BINARY_INV)           # Thresholding to create a binary image for contour detection
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE) # Find contours in the thresholded image to detect the fish

        if contours:
            # Assuming the largest contour is the fish
            fish_contour = max(contours, key=cv2.contourArea)

            # Draw the fish contour
            cv2.drawContours(annotated, [fish_contour], -1, (255, 0, 0), 2)  # Blue contour

            # Calculate the length of the fish contour
            fish_length_px = cv2.arcLength(fish_contour, closed=True)
            fish_length_cm = fish_length_px / pixels_per_cm

            # Calculate evenly spaced points along the fish contour
            num_dots = 10  # Number of dots to draw
            for i in range(num_dots + 1):
                # Calculate the point along the contour
                length_along_contour = (i / num_dots) * fish_length_px
                point = cv2.pointPolygonTest(fish_contour, (0, 0), True)
                
                # Get the coordinates of the point along the contour
                # Since pointPolygonTest returns a distance, we need to find the closest point
                closest_point = None
                min_dist = float('inf')

                for contour_point in fish_contour:
                    dist = np.linalg.norm(contour_point - point)
                    if dist < min_dist:
                        min_dist = dist
                        closest_point = contour_point[0]  # Get x, y coordinates

                if closest_point is not None:
                    cv2.circle(annotated, (closest_point[0], closest_point[1]), 5, (255, 0, 0), -1)  # Draw blue dots

        # Prepare image for model prediction
        fish_image = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
        fish_image = cv2.resize(fish_image, (224, 224))
        fish_image = np.expand_dims(fish_image, axis=0)
        fish_image = fish_image / 255.0

        # Predict fish size
        predicted_size = model.predict(fish_image)
        predicted_size_cm = predicted_size[0][0]

        # Display results
        col1.image(annotated, caption="✅ Ball detected and fish measured!")    # Annotated image with detected ball and fish contour
        col1.metric("🐟 Fish Length (cm)", f"{fish_length_cm:.1f}")              
        col1.metric("🐟 Predicted Fish Size (cm)", f"{predicted_size_cm:.1f}")
        col2.metric("⚫ Ball diameter (px)", f"{ball_diam_px}")
        col2.metric("📏 Pixels per cm", f"{pixels_per_cm:.1f}")
    else:
        col1.error("❌ No orange ball found!")                                  # If no circles are detected, show an error message
        col1.write("Tips:")
        col1.write("• Bright orange ball (no shadow)")
        col1.write("• Ball near the fish, same plane")
        col2.image(mask, caption="🔍 Orange detection (white=orange)", use_column_width=True)
        col2.image(hsv[:, :, :1], caption="HSV Hue (green=orange)", use_column_width=True)