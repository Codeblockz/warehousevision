import cv2
import numpy as np
import random


class Augmenter:
    """
    A collection of dataset augmentation methods including transformations, 
    blurring, resizing, and brightness adjustments. 

    NOTE: This class is used to transform data necessary for training WarehouseVision's models.
          Imagine that the output of `self.transform()` is fed directly to train the model.
    
    The following transformations are included:
    - Horizontal flipping: i.e., def horizontal_flip(**kwargs)
    - Gaussian blurring: i.e., def gaussian_blur_image(**kwargs)
    - Resizing: i.e., def resize(**kwargs)
    - Brightness and contrast adjustments: i.e., def change_brightness(**kwargs)
        - HINT: you may use cv2.addWeighted()

    NOTE: These methods uses **kwargs to accept arbitrary keyword arguments,
    but explicit parameter definitions improve clarity and usability.
    - "**kwargs" reference: https://www.geeksforgeeks.org/args-kwargs-python/

    Finally, Provide a demonstration and visualizations of these methods in `notebooks/augmentation.ipynb`.
    You will define your own keywords for "**kwargs".
    """

    
    @staticmethod
    def horizontal_flip(**kwargs):
        """
        Horizontally flip the image.

        :param image: Input image (numpy array)
        :return: Horizontally flipped image
        """
        image = kwargs.get('image')
        if image is None:
            raise ValueError("Image parameter is required")
        return cv2.flip(image, 1)

    @staticmethod
    def vertical_flip(**kwargs):
        """
        Vertically flip the image (needed for Task 4).

        :param image: Input image (numpy array)
        :return: Vertically flipped image
        """
        image = kwargs.get('image')
        if image is None:
            raise ValueError("Image parameter is required")
        return cv2.flip(image, 0)

    @staticmethod
    def gaussian_blur(**kwargs):
        """
        Apply Gaussian blur to the image.

        :param image: Input image (numpy array)
        :param kernel_size: Size of Gaussian kernel (default: 5)
        :return: Blurred image
        """
        image = kwargs.get('image')
        kernel_size = kwargs.get('kernel_size', 5)
        if image is None:
            raise ValueError("Image parameter is required")

        # Ensure kernel size is odd
        if kernel_size % 2 == 0:
            kernel_size += 1

        return cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)


    @staticmethod
    def resize(**kwargs):
        """
        Resize the image.

        :param image: Input image (numpy array)
        :param width: Target width
        :param height: Target height
        :return: Resized image
        """
        image = kwargs.get('image')
        width = kwargs.get('width', 416)
        height = kwargs.get('height', 416)
        if image is None:
            raise ValueError("Image parameter is required")

        return cv2.resize(image, (width, height))

    @staticmethod
    def change_brightness(**kwargs):
        """
        Adjust brightness and contrast of the image.

        :param image: Input image (numpy array)
        :param brightness: Brightness factor (1.0 = no change, >1.0 = brighter, <1.0 = darker)
        :param contrast: Contrast factor (1.0 = no change, default: 1.0)
        :return: Brightness/contrast adjusted image
        """
        image = kwargs.get('image')
        brightness = kwargs.get('brightness', 1.0)
        contrast = kwargs.get('contrast', 1.0)
        if image is None:
            raise ValueError("Image parameter is required")

        # Create matrices for brightness and contrast adjustment
        # Using cv2.convertScaleAbs for brightness: result = contrast * image + brightness_offset
        brightness_offset = int((brightness - 1.0) * 50)  # Scale brightness to reasonable range
        adjusted = cv2.convertScaleAbs(image, alpha=contrast, beta=brightness_offset)

        return adjusted

    @staticmethod
    def transform(**kwargs):
        """
        Apply random augmentations from the available methods.

        Internal Process:
        1. A list of available augmentation functions is created.
        2. The list is shuffled to introduce randomness.
        3. A random number of augmentations is selected.
        4. The selected augmentations are applied sequentially to the image.

        :param image: Input image (numpy array)
        :param kwargs: Additional parameters for transformations (if any)
        :return: Augmented image
        """
        image = kwargs.get('image')
        if image is None:
            raise ValueError("Image parameter is required")

        # List of available augmentation functions
        augmentations = [
            lambda img: Augmenter.horizontal_flip(image=img),
            lambda img: Augmenter.gaussian_blur(image=img, kernel_size=random.choice([3, 5, 7])),
            lambda img: Augmenter.change_brightness(image=img, brightness=random.uniform(0.7, 1.3))
        ]

        # Shuffle the list for randomness
        random.shuffle(augmentations)

        # Select random number of augmentations (1 to all)
        num_augmentations = random.randint(1, len(augmentations))
        selected_augmentations = augmentations[:num_augmentations]

        # Apply selected augmentations sequentially
        augmented_image = image.copy()
        for aug_func in selected_augmentations:
            augmented_image = aug_func(augmented_image)

        return augmented_image
        

"""
EXAMPLE RUNNER:

# Create an instance of Augmenter
augmenter = Augmenter()

kwargs = {"image": your_image, # Numpy type
            ... # Add more...
        }

# Apply random transformations
augmented_image = augmenter.transform(**kwargs)

# Display the original and transformed images
cv2.imshow("Original Image", image)
cv2.imshow("Augmented Image", augmented_image)
cv2.waitKey(0)
cv2.destroyAllWindows()
"""