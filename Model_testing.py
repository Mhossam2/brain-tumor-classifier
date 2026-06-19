import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input
import numpy as np
import cv2
import matplotlib.pyplot as plt
import os
from sklearn.metrics import classification_report, confusion_matrix

# Load the trained model
model = load_model("brain_tumor_resnet50_finetune.h5")

# Define class names (should match your training data structure)
class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']

def preprocess(image):
    """Enhanced preprocessing with denoising"""
    img = image.astype(np.uint8)

    # Convert to grayscale if needed
    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Apply median filter for salt & pepper noise reduction (kernel size 3)
    # img = cv2.medianBlur(img, 3)
    img = cv2.fastNlMeansDenoising(img, h=10) # h controls filter strength
    # Apply CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(img)

    # Convert back to RGB
    rgb = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)

    # ResNet50 preprocess input
    processed = preprocess_input(rgb.astype(np.float32))

    return processed

def preprocess_image(img_path):
    """Preprocess a single image for prediction"""
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    
    # Apply enhanced preprocessing with denoising
    img_array = preprocess(img_array)
    
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array

def predict_single_image(img_path):
    """Predict the class of a single image"""
    processed_img = preprocess_image(img_path)
    prediction = model.predict(processed_img)
    predicted_class = class_names[np.argmax(prediction)]
    confidence = np.max(prediction) * 100
    
    return predicted_class, confidence, prediction[0]

def test_single_image(img_path):
    """Test and display results for a single image"""
    predicted_class, confidence, probabilities = predict_single_image(img_path)
    
    # Display the image and prediction
    plt.figure(figsize=(12, 4))
    
    # Original image
    plt.subplot(1, 2, 1)
    img = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    plt.imshow(img_rgb)
    plt.title(f'Original Image\nPrediction: {predicted_class}\nConfidence: {confidence:.1f}%')
    plt.axis('off')
    
    # Probability distribution
    plt.subplot(1, 2, 2)
    bars = plt.bar(class_names, probabilities)
    plt.title('Class Probabilities')
    plt.ylabel('Probability')
    plt.xticks(rotation=45)
    
    # Highlight the predicted class
    max_idx = np.argmax(probabilities)
    bars[max_idx].set_color('red')
    
    plt.tight_layout()
    plt.show()
    
    print(f"Predicted Class: {predicted_class}")
    print(f"Confidence: {confidence:.2f}%")
    print("\nAll probabilities:")
    for i, class_name in enumerate(class_names):
        print(f"{class_name}: {probabilities[i]*100:.2f}%")

def evaluate_test_set():
    """Evaluate model on the entire test dataset"""
    test_dir = "Total_Testing/Testing"
    
    if not os.path.exists(test_dir):
        print(f"Test directory {test_dir} not found!")
        return
    
    all_predictions = []
    all_true_labels = []
    
    for class_idx, class_name in enumerate(class_names):
        class_dir = os.path.join(test_dir, class_name)
        if not os.path.exists(class_dir):
            print(f"Class directory {class_dir} not found!")
            continue
            
        print(f"Testing {class_name} images...")
        
        for img_file in os.listdir(class_dir):
            if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(class_dir, img_file)
                try:
                    predicted_class, confidence, _ = predict_single_image(img_path)
                    predicted_idx = class_names.index(predicted_class)
                    
                    all_predictions.append(predicted_idx)
                    all_true_labels.append(class_idx)
                except Exception as e:
                    print(f"Error processing {img_path}: {e}")
    
    # Generate classification report
    print("\n" + "="*50)
    print("CLASSIFICATION REPORT")
    print("="*50)
    print(classification_report(all_true_labels, all_predictions, target_names=class_names))
    
    # Generate confusion matrix
    cm = confusion_matrix(all_true_labels, all_predictions)
    
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.colorbar()
    
    # Add text annotations
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            plt.text(j, i, str(cm[i, j]), ha='center', va='center')
    
    plt.xticks(range(len(class_names)), class_names, rotation=45)
    plt.yticks(range(len(class_names)), class_names)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.show()
    
    # Calculate overall accuracy
    accuracy = np.sum(np.array(all_predictions) == np.array(all_true_labels)) / len(all_predictions)
    print(f"\nOverall Test Accuracy: {accuracy*100:.2f}%")

def main():
    """Main function to run the testing script"""
    print("Brain Tumor Classification Model Testing")
    print("="*50)
    
    while True:
        print("\nOptions:")
        print("1. Test single image")
        print("2. Evaluate entire test dataset")
        print("3. Exit")
        
        choice = input("\nEnter your choice (1-3): ")
        
        if choice == '1':
            img_path = input("Enter the path to the image: ")
            if os.path.exists(img_path):
                test_single_image(img_path)
            else:
                print("Image not found!")
                
        elif choice == '2':
            evaluate_test_set()
            
        elif choice == '3':
            print("Exiting...")
            break
            
        else:
            print("Invalid choice! Please enter 1, 2, or 3.")

if __name__ == "__main__":
    main()
