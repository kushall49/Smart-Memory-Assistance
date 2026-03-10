"""
Face detection module using MTCNN (via facenet-pytorch — no TensorFlow required).
Detects and extracts faces from images.
"""

import cv2
import numpy as np
import torch
from facenet_pytorch import MTCNN as FacenetMTCNN   # TF-free MTCNN included in facenet-pytorch
from typing import Optional, Tuple, Dict
import logging
import config

# Configure logging
logger = logging.getLogger(__name__)


class FaceDetector:
    """Face detector using MTCNN (facenet-pytorch backend)."""

    def __init__(self):
        """Initialize MTCNN face detector using facenet-pytorch (no TensorFlow)."""
        try:
            device = torch.device(config.MTCNN_DEVICE if hasattr(config, 'MTCNN_DEVICE') else 'cpu')
            self.detector = FacenetMTCNN(
                keep_all=True,
                device=device,
                thresholds=config.MTCNN_THRESHOLDS if hasattr(config, 'MTCNN_THRESHOLDS') else [0.6, 0.7, 0.7],
                min_face_size=config.MTCNN_MIN_FACE_SIZE if hasattr(config, 'MTCNN_MIN_FACE_SIZE') else 40,
            )
            logger.info("MTCNN face detector (facenet-pytorch) initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize MTCNN: {e}")
            raise

    def detect_faces(self, image: np.ndarray) -> list:
        """
        Detect all faces in image.

        Args:
            image: Input image (BGR format from OpenCV)

        Returns:
            list: List of detected faces with bounding boxes and confidence,
                  in the same format as the original mtcnn library:
                  [{'box': [x, y, w, h], 'confidence': float, 'keypoints': {}}]
        """
        try:
            # Convert BGR to RGB (MTCNN expects RGB)
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # facenet_pytorch MTCNN returns:
            #   boxes: ndarray of [x1, y1, x2, y2] per face, or None
            #   probs: ndarray of confidence per face, or None
            boxes, probs = self.detector.detect(rgb_image)

            if boxes is None:
                return []

            detections = []
            for box, prob in zip(boxes, probs):
                if prob is None:
                    continue
                x1, y1, x2, y2 = (max(0, int(v)) for v in box)
                w = max(1, x2 - x1)
                h = max(1, y2 - y1)
                detections.append({
                    'box':        [x1, y1, w, h],
                    'confidence': float(prob),
                    'keypoints':  {},          # facenet MTCNN.detect() omits landmarks
                })

            logger.debug(f"Detected {len(detections)} face(s)")
            return detections

        except Exception as e:
            logger.error(f"Error detecting faces: {e}")
            return []
    
    def get_largest_face(self, detections: list) -> Optional[Dict]:
        """
        Get the largest face from detections.
        
        Args:
            detections: List of face detections
            
        Returns:
            Optional[Dict]: Largest face detection, or None if no faces
        """
        if not detections:
            return None
        
        # Find largest face by area
        largest_face = max(
            detections,
            key=lambda d: d['box'][2] * d['box'][3]  # width * height
        )
        
        box = largest_face['box']
        confidence = largest_face['confidence']
        
        logger.debug(f"Largest face - Box: {box}, Confidence: {confidence:.3f}")
        
        return largest_face
    
    def validate_detection(self, detection: Dict) -> bool:
        """
        Validate face detection meets confidence threshold.
        
        Args:
            detection: Face detection dictionary
            
        Returns:
            bool: True if detection is valid, False otherwise
        """
        if detection is None:
            logger.warning("No face detection to validate")
            return False
        
        confidence = detection.get('confidence', 0.0)
        
        if confidence < config.MIN_DETECTION_CONFIDENCE:
            logger.warning(
                f"Face detection confidence {confidence:.3f} below threshold "
                f"{config.MIN_DETECTION_CONFIDENCE}"
            )
            return False
        
        logger.debug(f"Face detection validated - Confidence: {confidence:.3f}")
        return True
    
    def crop_face(self, image: np.ndarray, detection: Dict, padding: int = 0) -> Optional[np.ndarray]:
        """
        Crop face region from image.
        
        Args:
            image: Input image
            detection: Face detection dictionary
            padding: Additional padding around face (in pixels)
            
        Returns:
            Optional[np.ndarray]: Cropped face image, or None if failed
        """
        try:
            box = detection['box']
            x, y, w, h = box
            
            # Add padding
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = w + 2 * padding
            h = h + 2 * padding
            
            # Ensure coordinates are within image bounds
            x2 = min(image.shape[1], x + w)
            y2 = min(image.shape[0], y + h)
            
            # Crop face
            face = image[y:y2, x:x2]
            
            if face.size == 0:
                logger.error("Cropped face is empty")
                return None
            
            logger.debug(f"Face cropped - Region: ({x}, {y}, {w}, {h}), Shape: {face.shape}")
            return face
            
        except Exception as e:
            logger.error(f"Error cropping face: {e}")
            return None
    
    def detect_and_extract_largest_face(
        self,
        image_path: str,
        padding: int = 20
    ) -> Tuple[bool, Optional[np.ndarray], Optional[Dict]]:
        """
        Detect and extract the largest face from an image file.
        
        Args:
            image_path: Path to image file
            padding: Padding around face in pixels
            
        Returns:
            Tuple[bool, Optional[np.ndarray], Optional[Dict]]:
                - success: True if face detected and extracted successfully
                - face: Cropped face image (BGR format)
                - detection_info: Detection metadata (box, confidence, keypoints)
        """
        try:
            # Read image
            image = cv2.imread(image_path)
            if image is None:
                logger.error(f"Failed to read image: {image_path}")
                return False, None, None
            
            logger.info(f"Processing image: {image_path}, Shape: {image.shape}")
            
            # Detect faces
            detections = self.detect_faces(image)
            
            if not detections:
                logger.warning("No faces detected in image")
                return False, None, None
            
            # Get largest face
            largest_face = self.get_largest_face(detections)
            
            # Validate detection
            if not self.validate_detection(largest_face):
                logger.warning("Face detection failed validation")
                return False, None, None
            
            # Crop face
            face = self.crop_face(image, largest_face, padding)
            
            if face is None:
                logger.error("Failed to crop face")
                return False, None, None
            
            # Prepare detection info
            detection_info = {
                'box': largest_face['box'],
                'confidence': largest_face['confidence'],
                'keypoints': largest_face.get('keypoints', {}),
                'image_shape': image.shape,
                'face_shape': face.shape
            }
            
            logger.info(
                f"Face extracted successfully - "
                f"Confidence: {detection_info['confidence']:.3f}, "
                f"Shape: {face.shape}"
            )
            
            return True, face, detection_info
            
        except Exception as e:
            logger.error(f"Error in detect_and_extract_largest_face: {e}")
            return False, None, None
    
    def visualize_detection(
        self,
        image_path: str,
        detection_info: Dict,
        window_name: str = "Face Detection"
    ):
        """
        Visualize face detection on image.
        
        Args:
            image_path: Path to original image
            detection_info: Detection metadata
            window_name: Name of display window
        """
        if not config.SHOW_DEBUG_WINDOW:
            return
        
        try:
            image = cv2.imread(image_path)
            if image is None:
                logger.error(f"Failed to read image for visualization: {image_path}")
                return
            
            # Draw bounding box
            box = detection_info['box']
            x, y, w, h = box
            cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Draw confidence
            confidence = detection_info['confidence']
            label = f"Confidence: {confidence:.3f}"
            cv2.putText(
                image,
                label,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )
            
            # Draw keypoints if available
            keypoints = detection_info.get('keypoints', {})
            for key, point in keypoints.items():
                if point:
                    cv2.circle(image, tuple(point), 3, (0, 0, 255), -1)
            
            # Display
            cv2.imshow(window_name, image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            
        except Exception as e:
            logger.error(f"Error visualizing detection: {e}")


def main():
    """Test face detector."""
    logging.basicConfig(
        level=getattr(logging, config.LOG_LEVEL),
        format=config.LOG_FORMAT,
        datefmt=config.LOG_DATE_FORMAT
    )
    
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python detector.py <image_path>")
        return
    
    image_path = sys.argv[1]
    
    detector = FaceDetector()
    success, face, detection_info = detector.detect_and_extract_largest_face(image_path)
    
    if success:
        print(f"Face detected successfully!")
        print(f"Confidence: {detection_info['confidence']:.3f}")
        print(f"Face shape: {detection_info['face_shape']}")
        
        # Show detected face
        if config.SHOW_DEBUG_WINDOW:
            detector.visualize_detection(image_path, detection_info)
            cv2.imshow("Extracted Face", face)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    else:
        print("Failed to detect face")


if __name__ == "__main__":
    main()
