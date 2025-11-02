import itertools
import numpy as np
from .metrics import calculate_iou

class Loss:
    """
    *Modified* YOLO Loss for Hard Negative Mining.

    Attributes:
        num_classes (int): Number of classes.
        iou_threshold (float): Intersection over Union (IoU) threshold.
        lambda_coord (float): Weighting factor for localization loss.
        lambda_noobj (float): Weighting factor for no object confidence loss.
    """

    def __init__(self, iou_threshold=0.5, lambda_coord=0.5, lambda_obj=0.5, lambda_noobj=0.5, lambda_cls=0.5, num_classes=20):
        """
        Initialize the Loss object with the given parameters.

        Internal Process:
        1. Stores the provided hyperparameters as instance attributes.
        2. Defines the column names for loss components to track them in results.

        Args:
            num_classes (int): Number of classes.
            lambda_coord (float): Weighting factor for localization loss.
            lambda_obj (float): Weighting factor for objectness loss.
            lambda_noobj (float): Weighting factor for no object confidence loss.
            lambda_cls (float): Weighting factor for classification loss.
        """
        self.num_classes = num_classes
        self.lambda_coord = lambda_coord
        self.lambda_cls = lambda_cls
        self.lambda_obj = lambda_obj
        self.lambda_noobj = lambda_noobj
        self.columns = [
            'total_loss', 
            'loc_loss', 
            'conf_loss_obj', 
            'conf_loss_noobj', 
            'class_loss'
        ]
        self.iou_threshold = iou_threshold
    
    def get_predictions(self, predictions):
        """
        Extracts bounding box coordinates, objectness scores, and class scores from predictions.

        Internal Process:
        1. Iterates over predictions to extract bounding box coordinates.
        2. Extracts objectness scores.
        3. Extracts class scores.

        Args:
            predictions (list): List of predicted bounding boxes and associated scores.
        
        Returns:
            tuple: (bounding boxes, objectness scores, class scores)
        """
        # Flatten the nested list structure - predictions comes as [[[x1, y1, x2, y2, objectness, class_scores...]]]
        pred_boxes = []
        objectness_scores = []
        class_scores = []
        
        for image_preds in predictions:
            for pred in image_preds:
                # Extract bounding box coordinates (first 4 values)
                pred_boxes.append(pred[:4])
                # Extract objectness score (5th value, index 4)
                objectness_scores.append(pred[4])
                # Extract class scores (remaining values starting from index 5)
                class_scores.append(pred[5:5+self.num_classes])
        
        return (np.array(pred_boxes, dtype=np.float32), 
                np.array(objectness_scores, dtype=np.float32), 
                np.array(class_scores, dtype=np.float32)) 
    
    def get_annotations(self, annotations):
        """
        Extract ground truth bounding boxes and class IDs from annotations.
        
        Internal Process:
        1. Iterates over annotations to extract bounding box coordinates.
        2. Extracts the corresponding class labels.
        
        Args:
            annotations (list): List of ground truth annotations.
        
        Returns:
            tuple: (ground truth bounding boxes, class labels)
        """
        gt_boxes = []
        gt_class_ids = []
        
        for annotation in annotations:
            # annotation format: [class_id, x1, y1, x2, y2]
            class_id = annotation[0]
            bbox = annotation[1:5]  # x1, y1, x2, y2
            
            gt_class_ids.append(class_id)
            gt_boxes.append(bbox)
        
        return (np.array(gt_boxes, dtype=np.float32), 
                np.array(gt_class_ids, dtype=np.int32))

    def compute(self, predictions, annotations):
        """
        Compute the YOLO loss components.

        Internal Process:
        1. Extracts predictions and annotations of a single image/frame.
        2. Iterates through annotations to compute localization, confidence, and class loss.
        3. Computes total loss using predefined weighting factors.

        Args:
            predictions (list): List of predictions of a single image.
            annotations (list): List of ground truth annotations of a single image.

        Returns:
            dict: Dictionary containing the computed loss components.
        """
        loc_loss = 0.0 # localization loss
        class_loss = 0.0 # classification loss
        conf_loss_obj = 0.0 # with object (or confidence) loss
        conf_loss_noobj = 0.0 # no object (or confidence) loss
        
        # Handle empty cases
        if not predictions or not predictions[0]:
            return {
                "total_loss": 0.0, 
                "loc_loss": loc_loss, 
                "conf_loss_obj": conf_loss_obj, 
                "conf_loss_noobj": conf_loss_noobj, 
                "class_loss": class_loss
            }
        
        # Extract predictions and annotations using helper methods
        pred_boxes, objectness_scores, class_scores = self.get_predictions(predictions)
        
        if len(annotations) == 0:
            # No ground truth objects - all predictions are negative
            conf_loss_noobj = np.sum(objectness_scores ** 2) # BCE approximation
        else:
            gt_boxes, gt_class_ids = self.get_annotations(annotations)
            
            # For each prediction, find the best matching ground truth
            for i, pred_box in enumerate(pred_boxes):
                best_iou = 0.0
                best_gt_idx = -1
                
                # Convert prediction box to (x, y, w, h) format for IoU calculation
                pred_x1, pred_y1, pred_x2, pred_y2 = pred_box
                pred_w = pred_x2 - pred_x1
                pred_h = pred_y2 - pred_y1
                pred_box_xywh = (pred_x1, pred_y1, pred_w, pred_h)
                
                # Find best matching ground truth box
                for j, gt_box in enumerate(gt_boxes):
                    gt_x1, gt_y1, gt_x2, gt_y2 = gt_box
                    gt_w = gt_x2 - gt_x1
                    gt_h = gt_y2 - gt_y1
                    gt_box_xywh = (gt_x1, gt_y1, gt_w, gt_h)
                    
                    iou = calculate_iou(pred_box_xywh, gt_box_xywh)
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = j
                
                # Compute losses based on IoU
                if best_iou > self.iou_threshold:
                    # This prediction matches a ground truth object
                    gt_box = gt_boxes[best_gt_idx]
                    gt_class_id = gt_class_ids[best_gt_idx]
                    
                    # Localization loss (MSE between predicted and ground truth coordinates)
                    loc_loss += np.sum((pred_box - gt_box) ** 2)
                    
                    # Objectness loss (BCE for object presence)
                    target_objectness = 1.0
                    conf_loss_obj += (objectness_scores[i] - target_objectness) ** 2
                    
                    # Classification loss (BCE for correct class)
                    pred_class_scores = class_scores[i]
                    # Create one-hot target for ground truth class
                    target_class = np.zeros(self.num_classes)
                    if gt_class_id < self.num_classes:
                        target_class[gt_class_id] = 1.0
                    
                    # BCE loss for classification
                    class_loss += np.sum((pred_class_scores - target_class) ** 2)
                else:
                    # This prediction doesn't match any ground truth - it's a false positive
                    target_objectness = 0.0
                    conf_loss_noobj += (objectness_scores[i] - target_objectness) ** 2
        
        # Apply weighting factors
        weighted_loc_loss = self.lambda_coord * loc_loss
        weighted_class_loss = self.lambda_cls * class_loss
        weighted_conf_loss_obj = self.lambda_obj * conf_loss_obj
        weighted_conf_loss_noobj = self.lambda_noobj * conf_loss_noobj
        
        total_loss = weighted_loc_loss + weighted_class_loss + weighted_conf_loss_obj + weighted_conf_loss_noobj

        return {
            "total_loss": total_loss, 
            "loc_loss": weighted_loc_loss, 
            "conf_loss_obj": weighted_conf_loss_obj, 
            "conf_loss_noobj": weighted_conf_loss_noobj, 
            "class_loss": weighted_class_loss
        }
