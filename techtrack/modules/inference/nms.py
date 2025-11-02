import numpy as np
from typing import List, Tuple


class NMS:
    """
    Implements Non-Maximum Suppression (NMS) to filter redundant bounding boxes 
    in object detection.

    This class takes bounding boxes, confidence scores, and class IDs and applies 
    NMS to retain only the most relevant bounding boxes based on confidence scores 
    and Intersection over Union (IoU) thresholding.
    """

    def __init__(self, score_threshold: float, nms_iou_threshold: float) -> None:
        """
        Initializes the NMS filter with confidence and IoU thresholds.

        :param score_threshold: The minimum confidence score required to retain a bounding box.
        :param nms_iou_threshold: The Intersection over Union (IoU) threshold for non-maximum suppression.

        :ivar self.score_threshold: The threshold below which detections are discarded.
        :ivar self.nms_iou_threshold: The IoU threshold that determines whether two boxes 
                                      are considered redundant.
        """
        self.score_threshold = score_threshold
        self.nms_iou_threshold = nms_iou_threshold

    def filter(
        self,
        bboxes: List[List[int]],
        class_ids: List[int],
        scores: List[float],
        class_scores: List[float],
    ) -> Tuple[List[List[int]], List[int], List[float], List[float]]:
        """
        Applies Non-Maximum Suppression (NMS) to filter overlapping bounding boxes.

        :param bboxes: A list of bounding boxes, where each box is represented as 
                       [x, y, width, height]. (x, y) is the top-left corner.
        :param class_ids: A list of class IDs corresponding to each bounding box.
        :param scores: A list of confidence scores for each bounding box.
        :param class_scores: A list of class-specific scores for each detection.

        :return: A tuple containing:
            - **filtered_bboxes (List[List[int]])**: The final bounding boxes after NMS.
            - **filtered_class_ids (List[int])**: The class IDs of retained bounding boxes.
            - **filtered_scores (List[float])**: The confidence scores of retained bounding boxes.
            - **filtered_class_scores (List[float])**: The class-specific scores of retained boxes.

        **How NMS Works:**
        - The function selects the bounding box with the highest confidence.
        - It suppresses any boxes that have a high IoU (overlapping area) with this selected box.
        - This process is repeated until all valid boxes are retained.

        **Example Usage:**
        ```python
        nms_processor = NMS(score_threshold=0.5, nms_iou_threshold=0.4)
        final_bboxes, final_class_ids, final_scores, final_class_scores = nms_processor.filter(
            bboxes, class_ids, scores, class_scores
        )
        ```
        """
        if not bboxes:
            return [], [], [], []
        
        # First filter by score threshold
        score_mask = np.array(scores) > self.score_threshold
        
        if not np.any(score_mask):
            return [], [], [], []
            
        # Keep only detections above threshold
        filtered_bboxes_pre = [bbox for i, bbox in enumerate(bboxes) if score_mask[i]]
        filtered_class_ids_pre = [class_id for i, class_id in enumerate(class_ids) if score_mask[i]]
        filtered_scores_pre = [score for i, score in enumerate(scores) if score_mask[i]]
        filtered_class_scores_pre = [cls_score for i, cls_score in enumerate(class_scores) if score_mask[i]]
        
        # Convert lists to numpy arrays for easier manipulation
        bboxes_np = np.array(filtered_bboxes_pre)
        scores_np = np.array(filtered_scores_pre)
        
        # Get indices sorted by confidence score in descending order
        sorted_indices = np.argsort(scores_np)[::-1]
        
        keep_indices = []
        
        while len(sorted_indices) > 0:
            # Select the index with highest score
            current_idx = sorted_indices[0]
            keep_indices.append(current_idx)
            
            if len(sorted_indices) == 1:
                break
                
            # Get current bounding box
            current_box = bboxes_np[current_idx]
            
            # Calculate IoU between current box and remaining boxes
            remaining_indices = sorted_indices[1:]
            ious = []
            
            for idx in remaining_indices:
                other_box = bboxes_np[idx]
                iou = self._calculate_iou(current_box, other_box)
                ious.append(iou)
            
            ious = np.array(ious)
            
            # Keep only boxes with IoU below threshold
            keep_mask = ious <= self.nms_iou_threshold
            sorted_indices = remaining_indices[keep_mask]
        
        # Build filtered results using the pre-filtered lists
        filtered_bboxes = [filtered_bboxes_pre[i] for i in keep_indices]
        filtered_class_ids = [filtered_class_ids_pre[i] for i in keep_indices]
        filtered_scores = [filtered_scores_pre[i] for i in keep_indices]
        filtered_class_scores = [filtered_class_scores_pre[i] for i in keep_indices]
        
        return filtered_bboxes, filtered_class_ids, filtered_scores, filtered_class_scores
    
    def _calculate_iou(self, box1: List[int], box2: List[int]) -> float:
        """Calculate Intersection over Union (IoU) between two bounding boxes."""
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2
        
        # Calculate coordinates of intersection rectangle
        x_left = max(x1, x2)
        y_top = max(y1, y2)
        x_right = min(x1 + w1, x2 + w2)
        y_bottom = min(y1 + h1, y2 + h2)
        
        # Check if there is intersection
        if x_right <= x_left or y_bottom <= y_top:
            return 0.0
        
        # Calculate intersection area
        intersection_area = (x_right - x_left) * (y_bottom - y_top)
        
        # Calculate union area
        box1_area = w1 * h1
        box2_area = w2 * h2
        union_area = box1_area + box2_area - intersection_area
        
        # Calculate IoU
        if union_area == 0:
            return 0.0
        
        return intersection_area / union_area
