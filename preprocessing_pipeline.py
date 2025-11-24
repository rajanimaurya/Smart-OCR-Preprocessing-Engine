# !pip install opencv-python matplotlib pyiqa

import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
import pyiqa
import os
import mimetypes
from PIL import Image
import PyPDF2
import pdf2image
import tempfile
import warnings
warnings.filterwarnings('ignore')

class OCRPreprocessor:
    def __init__(self, input_path, policies, device=None):
        self.input_path = input_path
        self.original_policies = policies.copy()  # Save original policies
        self.policies = policies
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.image = None
        self.processed_image = None
        self.quality_score = None
        self.is_pdf = False
        self.pdf_pages = []
        
        # NIQE metric setup (always enabled for quality check)
        try:
            self.niqe_metric = pyiqa.create_metric('niqe', device=self.device)
        except Exception as e:
            print(f"Warning: Could not initialize NIQE metric: {e}")
            self.niqe_metric = None
            
        # Validate input file
        self._validate_input()

    def _validate_input(self):
        """Validate the input file and determine its type"""
        if not os.path.exists(self.input_path):
            raise FileNotFoundError(f"The file {self.input_path} does not exist.")
            
        # Get file type
        file_type, _ = mimetypes.guess_type(self.input_path)
        
        if file_type is None:
            # Try to determine by extension
            ext = os.path.splitext(self.input_path)[1].lower()
            if ext == '.pdf':
                file_type = 'application/pdf'
            else:
                raise ValueError(f"Could not determine file type for {self.input_path}")
        
        # Handle different file types
        if file_type.startswith('image/'):
            self._load_image()
        elif file_type == 'application/pdf':
            self.is_pdf = True
            self._load_pdf()
        else:
            raise ValueError(f"Unsupported file type: {file_type}. Only images and PDFs are supported.")

    def _load_image(self):
        """Load image from file"""
        try:
            self.image = cv2.imread(self.input_path)
            if self.image is None:
                raise ValueError(f"Could not read image from {self.input_path}")
            self.processed_image = self.image.copy()
        except Exception as e:
            raise ValueError(f"Error loading image: {e}")

    def _load_pdf(self):
        """Load PDF and convert to images"""
        try:
            # Convert PDF to images
            self.pdf_pages = pdf2image.convert_from_path(self.input_path)
            print(f"PDF converted to {len(self.pdf_pages)} pages")
            
            # Process first page by default
            if self.pdf_pages:
                self.image = cv2.cvtColor(np.array(self.pdf_pages[0]), cv2.COLOR_RGB2BGR)
                self.processed_image = self.image.copy()
            else:
                raise ValueError("PDF contains no pages")
        except Exception as e:
            raise ValueError(f"Error processing PDF: {e}")

    def check_quality(self):
        """Check image quality and adjust processing policies accordingly"""
        if not self.niqe_metric:
            print("Warning: NIQE metric not available, using default policies")
            return
            
        try:
            # Convert to RGB for quality assessment
            if len(self.processed_image.shape) == 2:  # grayscale
                image_rgb = cv2.cvtColor(self.processed_image, cv2.COLOR_GRAY2RGB)
            else:
                image_rgb = cv2.cvtColor(self.processed_image, cv2.COLOR_BGR2RGB)
                
            image_tensor = torch.from_numpy(image_rgb).float() / 255.0
            image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                self.quality_score = self.niqe_metric(image_tensor).item()
                
            print(f"Quality Score (NIQE): {self.quality_score:.4f}")
            
            # Apply quality-based processing logic
            quality_threshold = 5.0
            
            if self.quality_score < quality_threshold:
                # Good quality (score < 5) - apply only mandatory preprocessing
                print("Image quality is GOOD - applying only MANDATORY preprocessing")
                # Disable optional preprocessing steps
                self.policies["denoise"] = False
                self.policies["contrast_enhance"] = False
            else:
                # Poor quality (score >= 5) - apply both mandatory and optional preprocessing
                print("Image quality is POOR - applying MANDATORY and OPTIONAL preprocessing")
                # Enable all preprocessing steps
                self.policies["denoise"] = True
                self.policies["contrast_enhance"] = True
                
        except Exception as e:
            print(f"Warning: Quality check failed: {e}")

    def grayscale(self):
        # Grayscale is always applied (mandatory)
        if len(self.processed_image.shape) == 3:  # color image
            self.processed_image = cv2.cvtColor(self.processed_image, cv2.COLOR_BGR2GRAY)
            print("Grayscale applied (mandatory)")

    def denoise(self):
        if self.policies.get("denoise", False):
            try:
                if len(self.processed_image.shape) == 2:  # grayscale
                    self.processed_image = cv2.fastNlMeansDenoising(self.processed_image)
                else:  # color
                    self.processed_image = cv2.fastNlMeansDenoisingColored(self.processed_image, None, 10, 10, 7, 21)
                print("Denoising applied (optional)")
            except Exception as e:
                print(f"Warning: Denoising failed: {e}")

    def enhance_contrast(self):
        if self.policies.get("contrast_enhance", False):
            try:
                if len(self.processed_image.shape) == 2:  # grayscale
                    self.processed_image = cv2.equalizeHist(self.processed_image)
                else:
                    ycrcb = cv2.cvtColor(self.processed_image, cv2.COLOR_BGR2YCrCb)
                    ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
                    self.processed_image = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
                print("Contrast Enhancement applied (optional)")
            except Exception as e:
                print(f"Warning: Contrast enhancement failed: {e}")

    def resize(self):
        # Resize is always applied (mandatory)
        if "resize" in self.policies:
            try:
                target_dpi = self.policies["resize"].get("dpi", None)
                if target_dpi:
                    scale_factor = target_dpi / 72  # assuming original 72 DPI
                    new_width = int(self.processed_image.shape[1] * scale_factor)
                    new_height = int(self.processed_image.shape[0] * scale_factor)
                    self.processed_image = cv2.resize(self.processed_image, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
                    print(f"Resized to {new_width}x{new_height} (mandatory)")
            except Exception as e:
                print(f"Warning: Resizing failed: {e}")

    def save(self, output_path=None):
        try:
            if output_path is None:
                base_name = os.path.splitext(os.path.basename(self.input_path))[0]
                output_path = f"processed_{base_name}.png"
            
            # Create output directory if it doesn't exist
            os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
            
            cv2.imwrite(output_path, self.processed_image)
            print(f"Processed image saved as: {output_path}")
            return output_path
        except Exception as e:
            print(f"Error saving image: {e}")
            return None

    def show_images(self):
        try:
            plt.figure(figsize=(15, 6))
            
            # Original image
            plt.subplot(1, 3, 1)
            if len(self.image.shape) == 2:
                plt.imshow(self.image, cmap='gray')
            else:
                plt.imshow(cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB))
            plt.title("Original Image")
            
            # Processed image
            plt.subplot(1, 3, 2)
            if len(self.processed_image.shape) == 2:
                plt.imshow(self.processed_image, cmap='gray')
            else:
                plt.imshow(cv2.cvtColor(self.processed_image, cv2.COLOR_BGR2RGB))
            plt.title("Processed Image")
            
            # Quality information
            plt.subplot(1, 3, 3)
            plt.text(0.1, 0.6, f"Quality Score: {self.quality_score:.2f}\n"
                     f"Threshold: 5.0\n"
                     f"Grayscale: Applied\n"
                     f"Resize: Applied\n"
                     f"Denoise: {'Applied' if self.policies.get('denoise', False) else 'Skipped'}\n"
                     f"Contrast: {'Applied' if self.policies.get('contrast_enhance', False) else 'Skipped'}", 
                     fontsize=12, va='center')
            plt.axis('off')
            plt.title("Processing Information")
            
            plt.tight_layout()
            plt.show()
        except Exception as e:
            print(f"Warning: Could not display images: {e}")

    def process_all_pdf_pages(self):
        """Process all pages of a PDF document"""
        if not self.is_pdf:
            print("Not a PDF file, processing single image")
            self.run_pipeline()
            return [self.processed_image]
        
        processed_pages = []
        base_name = os.path.splitext(os.path.basename(self.input_path))[0]
        
        for i, page in enumerate(self.pdf_pages):
            print(f"Processing page {i+1}/{len(self.pdf_pages)}")
            self.image = cv2.cvtColor(np.array(page), cv2.COLOR_RGB2BGR)
            self.processed_image = self.image.copy()
            
            # Run the processing pipeline
            self.run_pipeline(save=False, show=False)
            
            # Save each page
            output_path = f"processed_{base_name}_page_{i+1}.png"
            self.save(output_path)
            processed_pages.append(self.processed_image.copy())
        
        return processed_pages

    def run_pipeline(self, save=True, show=True):
        print("Starting OCR Preprocessing Pipeline...")
        print("=" * 50)
        
        try:
            # Always check quality first to determine processing mode
            self.check_quality()
            
            # Apply processing steps
            self.grayscale()  # Always applied (mandatory)
            self.denoise()    # Conditionally applied based on quality
            self.enhance_contrast()  # Conditionally applied based on quality
            self.resize()     # Always applied (mandatory)
            
            if save:
                self.save()
            if show:
                self.show_images()
                
            print("=" * 50)
            print("OCR Preprocessing Pipeline Completed!")
        except Exception as e:
            print(f"Error in processing pipeline: {e}")
            raise

# Example usage with error handling
try:
    # Define policies - note that denoise and contrast_enhance will be adjusted based on quality
    policies = {
        "quality_check": {"enabled": True, "threshold": 5.0},
        "grayscale": True,  # Always applied (mandatory)
        "denoise": True,    # Will be adjusted based on quality
        "contrast_enhance": True,  # Will be adjusted based on quality
        "resize": {"dpi": 300}  # Always applied (mandatory)
    }

    # You can use any image or PDF file path here
    input_path = "test2.jpeg"  # or "document.pdf"
    
    preprocessor = OCRPreprocessor(input_path=input_path, policies=policies)
    
    # For PDFs, process all pages
    if preprocessor.is_pdf:
        processed_pages = preprocessor.process_all_pdf_pages()
        print(f"Processed {len(processed_pages)} PDF pages")
    else:
        preprocessor.run_pipeline()
        
except FileNotFoundError as e:
    print(f"File error: {e}")
except ValueError as e:
    print(f"Validation error: {e}")
except Exception as e:
    print(f"Unexpected error: {e}")