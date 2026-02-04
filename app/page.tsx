"use client";
import jsQR from "jsqr";
import { useCallback, useEffect, useState, useRef } from "react";

// OpenCV type declaration
declare const cv: {
  Mat: {
    new(): CVMat;
    zeros: (rows: number, cols: number, type: number) => CVMat;
    ones: (rows: number, cols: number, type: number) => CVMat;
  };
  MatVector: new () => CVMatVector;
  matFromImageData: (data: ImageData) => CVMat;
  cvtColor: (src: CVMat, dst: CVMat, code: number) => void;
  bitwise_not: (src: CVMat, dst: CVMat) => void;
  getStructuringElement: (shape: number, size: { width: number; height: number }) => CVMat;
  morphologyEx: (src: CVMat, dst: CVMat, op: number, kernel: CVMat) => void;
  threshold: (src: CVMat, dst: CVMat, thresh: number, maxval: number, type: number) => void;
  adaptiveThreshold: (src: CVMat, dst: CVMat, maxValue: number, adaptiveMethod: number, thresholdType: number, blockSize: number, C: number) => void;
  GaussianBlur: (src: CVMat, dst: CVMat, ksize: { width: number; height: number }, sigmaX: number) => void;
  filter2D: (src: CVMat, dst: CVMat, ddepth: number, kernel: CVMat, anchor: { x: number; y: number }, delta: number, borderType: number) => void;
  Laplacian: (src: CVMat, dst: CVMat, ddepth: number, ksize: number, scale?: number, delta?: number, borderType?: number) => void;
  addWeighted: (src1: CVMat, alpha: number, src2: CVMat, beta: number, gamma: number, dst: CVMat) => void;
  subtract: (src1: CVMat, src2: CVMat, dst: CVMat) => void;
  add: (src1: CVMat, src2: CVMat, dst: CVMat) => void;
  findContours: (src: CVMat, contours: CVMatVector, hierarchy: CVMat, mode: number, method: number) => void;
  contourArea: (contour: CVMat) => number;
  boundingRect: (contour: CVMat) => { x: number; y: number; width: number; height: number };
  Size: new (width: number, height: number) => { width: number; height: number };
  COLOR_RGBA2GRAY: number;
  COLOR_RGB2GRAY: number;
  COLOR_GRAY2RGBA: number;
  MORPH_ELLIPSE: number;
  MORPH_RECT: number;
  MORPH_CLOSE: number;
  MORPH_OPEN: number;
  MORPH_DILATE: number;
  THRESH_BINARY: number;
  THRESH_BINARY_INV: number;
  THRESH_OTSU: number;
  ADAPTIVE_THRESH_GAUSSIAN_C: number;
  ADAPTIVE_THRESH_MEAN_C: number;
  RETR_TREE: number;
  CHAIN_APPROX_SIMPLE: number;
  CV_8U: number;
  CV_32F: number;
  BORDER_DEFAULT: number;
  onRuntimeInitialized: () => void;
};

interface CVMat {
  data: Uint8Array;
  data32S: Int32Array;
  channels: () => number;
  clone: () => CVMat;
  copyTo: (dst: CVMat) => void;
  delete: () => void;
  rows: number;
  cols: number;
}

interface CVMatVector {
  size: () => number;
  get: (index: number) => CVMat;
  delete: () => void;
}

// Finder pattern (corner eye) interface
interface FinderPattern {
  x: number;
  y: number;
  width: number;
  height: number;
  centerX: number;
  centerY: number;
  area: number;
  nestingLevel: number;
  position?: 'top-left' | 'top-right' | 'bottom-left';
  isStandard?: boolean; // Whether it appears to be a standard QR finder pattern
}

// Preprocessing step preview interface
interface PreprocessingPreview {
  step: string;
  imageUrl: string;
  description: string;
}

// QR preprocessing result
interface PreprocessedQR {
  processedImageData: ImageData;
  dotsOnlyImageData: ImageData;
  cornerEyesMask: ImageData;
  standardCornersImageData: ImageData;
  previews: PreprocessingPreview[];
  detectedPatterns: FinderPattern[];
  moduleSize: number;
  qrSize: number;
}

// Types
interface QRLocation {
  topLeftCorner: { x: number; y: number };
  topRightCorner: { x: number; y: number };
  bottomLeftCorner: { x: number; y: number };
  bottomRightCorner: { x: number; y: number };
}

interface QRResult {
  data: string;
  location: QRLocation;
  croppedImageUrl: string | null;
  processedImageUrl: string | null;
  strategy: string;
}

type ProcessingStep =
  | "idle"
  | "loading-image"
  | "detecting-qr"
  | "cropping-qr"
  | "complete"
  | "error";

export default function Home() {
  const [result, setResult] = useState<QRResult | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [cvReady, setCvReady] = useState(false);
  const [cvLoading, setCvLoading] = useState(false);
  const [cvLoadingProgress, setCvLoadingProgress] = useState(0);
  const [cvLoadingStatus, setCvLoadingStatus] = useState("Checking...");
  const [kernelSize, setKernelSize] = useState(9);
  const [processingStep, setProcessingStep] = useState<ProcessingStep>("idle");
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [processingLog, setProcessingLog] = useState<string[]>([]);
  const [processedImageUrl, setProcessedImageUrl] = useState<string | null>(null);
  const [manualMorphPreview, setManualMorphPreview] = useState<string | null>(null);
  const [currentStrategy, setCurrentStrategy] = useState<string>("");
  const [strategiesCompleted, setStrategiesCompleted] = useState<string[]>([]);
  const [cornerEyesPreview, setCornerEyesPreview] = useState<string | null>(null);
  const [qrWithEyesPreview, setQrWithEyesPreview] = useState<string | null>(null);
  const [detectedFinderPatterns, setDetectedFinderPatterns] = useState<FinderPattern[]>([]);
  const [preprocessingPreviews, setPreprocessingPreviews] = useState<PreprocessingPreview[]>([]);
  const [dotsOnlyPreview, setDotsOnlyPreview] = useState<string | null>(null);
  const [standardCornersPreview, setStandardCornersPreview] = useState<string | null>(null);
  const [mergedPreview, setMergedPreview] = useState<string | null>(null);
  const abortRef = useRef(false);
  const logContainerRef = useRef<HTMLDivElement>(null);

  // Helper to convert ImageData to data URL
  const imageDataToUrl = useCallback((imageData: ImageData): string => {
    const canvas = document.createElement("canvas");
    canvas.width = imageData.width;
    canvas.height = imageData.height;
    const ctx = canvas.getContext("2d");
    if (ctx) {
      ctx.putImageData(imageData, 0, 0);
    }
    return canvas.toDataURL("image/png");
  }, []);

  const addLog = useCallback((msg: string) => {
    setProcessingLog(prev => {
      const newLogs = [...prev, msg];
      // Auto-scroll to bottom
      setTimeout(() => {
        if (logContainerRef.current) {
          logContainerRef.current.scrollTop = logContainerRef.current.scrollHeight;
        }
      }, 10);
      return newLogs;
    });

    // Track strategy changes
    if (msg.startsWith("Strategy ")) {
      setCurrentStrategy(msg);
      setStrategiesCompleted(prev => [...prev, msg.split(":")[0]]);
    }

    console.log(msg);
  }, []);

  // Load OpenCV.js on component mount with progress tracking
  useEffect(() => {
    const loadOpenCV = () => {
      // Check if already loaded
      if (typeof window !== "undefined" && typeof cv !== "undefined" && cv.Mat) {
        setCvReady(true);
        setCvLoadingStatus("Ready");
        return;
      }

      // Check if script already exists
      const existingScript = document.querySelector('script[src="/opencv.js"]');
      if (existingScript) {
        setCvLoadingStatus("Waiting for initialization...");
        const checkCV = setInterval(() => {
          if (typeof cv !== "undefined" && cv.Mat) {
            setCvReady(true);
            setCvLoading(false);
            setCvLoadingStatus("Ready");
            setCvLoadingProgress(100);
            clearInterval(checkCV);
          }
        }, 200);
        return;
      }

      setCvLoading(true);
      setCvLoadingProgress(0);
      setCvLoadingStatus("Downloading OpenCV.js...");

      const script = document.createElement("script");
      script.src = "/opencv.js";
      script.async = true;

      // Track download progress (approximate)
      const startTime = Date.now();

      const progressInterval = setInterval(() => {
        const elapsed = Date.now() - startTime;
        // Rough estimate: assume 2-5MB/s download speed
        const estimatedProgress = Math.min(90, (elapsed / 2000) * 100);
        setCvLoadingProgress(estimatedProgress);
      }, 100);

      script.onload = () => {
        clearInterval(progressInterval);
        setCvLoadingProgress(90);
        setCvLoadingStatus("Initializing WebAssembly...");

        // Check for cv initialization
        let checkCount = 0;
        const maxChecks = 100; // 10 seconds max wait

        const checkCV = setInterval(() => {
          checkCount++;

          if (typeof cv !== "undefined") {
            // Check if onRuntimeInitialized exists
            if (cv.onRuntimeInitialized !== undefined) {
              setCvLoadingProgress(95);
              setCvLoadingStatus("Finalizing...");

              // Set up initialization callback
              const originalCallback = cv.onRuntimeInitialized;
              cv.onRuntimeInitialized = () => {
                setCvReady(true);
                setCvLoading(false);
                setCvLoadingStatus("Ready");
                setCvLoadingProgress(100);
                console.log("OpenCV.js is ready");
                if (originalCallback) originalCallback();
              };

              // If already initialized, set ready immediately
              if (cv.Mat) {
                setCvReady(true);
                setCvLoading(false);
                setCvLoadingStatus("Ready");
                setCvLoadingProgress(100);
              }

              clearInterval(checkCV);
            } else if (cv.Mat) {
              // Already initialized
              setCvReady(true);
              setCvLoading(false);
              setCvLoadingStatus("Ready");
              setCvLoadingProgress(100);
              clearInterval(checkCV);
            }
          }

          if (checkCount >= maxChecks) {
            clearInterval(checkCV);
            setCvLoadingStatus("Initialization timeout - trying to continue...");
            setCvLoading(false);
            // Try to use cv anyway if it exists
            if (typeof cv !== "undefined" && cv.Mat) {
              setCvReady(true);
            }
          }
        }, 100);
      };

      script.onerror = () => {
        clearInterval(progressInterval);
        setCvLoading(false);
        setCvLoadingStatus("Failed to load OpenCV.js");
        console.error("Failed to load OpenCV.js");
      };

      document.body.appendChild(script);
    };

    loadOpenCV();
  }, []);

  // Try to decode QR from ImageData
  const tryDecode = useCallback((imageData: ImageData, strategyName: string): { data: string; location: QRLocation } | null => {
    try {
      const qrCode = jsQR(imageData.data, imageData.width, imageData.height, {
        inversionAttempts: "attemptBoth",
      });

      // Validate: must have location AND non-empty data
      if (qrCode && qrCode.location && qrCode.data && qrCode.data.trim().length > 0) {
        // Additional validation: QR should not span the entire image (likely false positive)
        const loc = qrCode.location;
        const qrWidth = Math.abs(loc.topRightCorner.x - loc.topLeftCorner.x);
        const qrHeight = Math.abs(loc.bottomLeftCorner.y - loc.topLeftCorner.y);

        // If QR covers more than 95% of both dimensions, it's suspicious
        const widthRatio = qrWidth / imageData.width;
        const heightRatio = qrHeight / imageData.height;

        if (widthRatio > 0.95 && heightRatio > 0.95) {
          addLog(`⚠ Suspicious detection (covers ${Math.round(widthRatio * 100)}%x${Math.round(heightRatio * 100)}% of image): ${strategyName}`);
          // Still allow it if the data looks valid (URLs, text, etc.)
          if (qrCode.data.length < 3) {
            return null; // Too short data + covers whole image = false positive
          }
        }

        addLog(`✓ Found QR with strategy: ${strategyName}`);
        return { data: qrCode.data, location: qrCode.location };
      }
    } catch (e) {
      console.error(`Decode error (${strategyName}):`, e);
    }
    return null;
  }, [addLog]);

  // Flatten transparency - composite on white background (ESSENTIAL for transparent PNGs)
  const flattenTransparency = useCallback((imageData: ImageData): ImageData => {
    const data = new Uint8ClampedArray(imageData.data);
    for (let i = 0; i < data.length; i += 4) {
      const alpha = data[i + 3] / 255;
      if (alpha < 1) {
        // Blend with white background: Result = (Color * Alpha) + (White * (1 - Alpha))
        data[i] = Math.round(data[i] * alpha + 255 * (1 - alpha));     // R
        data[i + 1] = Math.round(data[i + 1] * alpha + 255 * (1 - alpha)); // G
        data[i + 2] = Math.round(data[i + 2] * alpha + 255 * (1 - alpha)); // B
        data[i + 3] = 255; // Force solid alpha
      }
    }
    return new ImageData(data, imageData.width, imageData.height);
  }, []);

  // Add quiet zone (white border) - ESSENTIAL for QR codes without borders
  const addQuietZone = useCallback((imageData: ImageData, padding: number = 40): ImageData => {
    const newWidth = imageData.width + padding * 2;
    const newHeight = imageData.height + padding * 2;
    const canvas = document.createElement("canvas");
    canvas.width = newWidth;
    canvas.height = newHeight;
    const ctx = canvas.getContext("2d");
    if (!ctx) return imageData;

    // Fill with solid white background
    ctx.fillStyle = "white";
    ctx.fillRect(0, 0, newWidth, newHeight);

    // Draw original image in center
    const tempCanvas = document.createElement("canvas");
    tempCanvas.width = imageData.width;
    tempCanvas.height = imageData.height;
    const tempCtx = tempCanvas.getContext("2d");
    if (tempCtx) {
      tempCtx.putImageData(imageData, 0, 0);
      ctx.drawImage(tempCanvas, padding, padding);
    }

    return ctx.getImageData(0, 0, newWidth, newHeight);
  }, []);

  // Check if image has significant transparency
  const hasTransparency = useCallback((imageData: ImageData): boolean => {
    let transparentPixels = 0;
    const totalPixels = imageData.width * imageData.height;

    for (let i = 3; i < imageData.data.length; i += 4) {
      if (imageData.data[i] < 250) {
        transparentPixels++;
      }
    }

    return transparentPixels > totalPixels * 0.01; // More than 1% transparent
  }, []);

  // Apply morphological processing with specific kernel size
  const applyMorphology = useCallback(
    (imageData: ImageData, kSize: number, shape: "ellipse" | "rect" = "ellipse"): ImageData | null => {
      if (!cvReady || typeof cv === "undefined") return null;

      try {
        const src = cv.matFromImageData(imageData);
        const gray = new cv.Mat();
        cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);

        const inverted = new cv.Mat();
        cv.bitwise_not(gray, inverted);

        const kernel = cv.getStructuringElement(
          shape === "ellipse" ? cv.MORPH_ELLIPSE : cv.MORPH_RECT,
          new cv.Size(kSize, kSize)
        );

        const closed = new cv.Mat();
        cv.morphologyEx(inverted, closed, cv.MORPH_CLOSE, kernel);

        const final = new cv.Mat();
        cv.bitwise_not(closed, final);

        const rgba = new cv.Mat();
        cv.cvtColor(final, rgba, cv.COLOR_GRAY2RGBA);

        const result = new ImageData(
          new Uint8ClampedArray(rgba.data),
          imageData.width,
          imageData.height
        );

        src.delete(); gray.delete(); inverted.delete();
        kernel.delete(); closed.delete(); final.delete(); rgba.delete();

        return result;
      } catch (e) {
        console.error("Morphology error:", e);
        return null;
      }
    },
    [cvReady]
  );

  // Apply aggressive morphology for dot-style QRs (heavy dilation + closing)
  const applyDotStyleMorphology = useCallback(
    (imageData: ImageData, dilateSize: number, closeSize: number): ImageData | null => {
      if (!cvReady || typeof cv === "undefined") return null;

      try {
        const src = cv.matFromImageData(imageData);
        const gray = new cv.Mat();
        cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);

        // Invert: make dots white on black
        const inverted = new cv.Mat();
        cv.bitwise_not(gray, inverted);

        // Heavy dilation to expand dots
        const dilateKernel = cv.getStructuringElement(
          cv.MORPH_ELLIPSE,
          new cv.Size(dilateSize, dilateSize)
        );
        const dilated = new cv.Mat();
        cv.morphologyEx(inverted, dilated, cv.MORPH_DILATE, dilateKernel);

        // Closing to connect nearby dots
        const closeKernel = cv.getStructuringElement(
          cv.MORPH_RECT,
          new cv.Size(closeSize, closeSize)
        );
        const closed = new cv.Mat();
        cv.morphologyEx(dilated, closed, cv.MORPH_CLOSE, closeKernel);

        // Invert back
        const final = new cv.Mat();
        cv.bitwise_not(closed, final);

        const rgba = new cv.Mat();
        cv.cvtColor(final, rgba, cv.COLOR_GRAY2RGBA);

        const result = new ImageData(
          new Uint8ClampedArray(rgba.data),
          imageData.width,
          imageData.height
        );

        src.delete(); gray.delete(); inverted.delete();
        dilateKernel.delete(); dilated.delete();
        closeKernel.delete(); closed.delete();
        final.delete(); rgba.delete();

        return result;
      } catch (e) {
        console.error("Dot-style morphology error:", e);
        return null;
      }
    },
    [cvReady]
  );

  // Apply opening then closing for dot patterns (removes gaps, smooths)
  const applyOpenClose = useCallback(
    (imageData: ImageData, openSize: number, closeSize: number): ImageData | null => {
      if (!cvReady || typeof cv === "undefined") return null;

      try {
        const src = cv.matFromImageData(imageData);
        const gray = new cv.Mat();
        cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);

        const inverted = new cv.Mat();
        cv.bitwise_not(gray, inverted);

        // Opening first (erode then dilate) - removes small noise
        const openKernel = cv.getStructuringElement(
          cv.MORPH_ELLIPSE,
          new cv.Size(openSize, openSize)
        );
        const opened = new cv.Mat();
        cv.morphologyEx(inverted, opened, cv.MORPH_OPEN, openKernel);

        // Closing (dilate then erode) - fills gaps
        const closeKernel = cv.getStructuringElement(
          cv.MORPH_RECT,
          new cv.Size(closeSize, closeSize)
        );
        const closed = new cv.Mat();
        cv.morphologyEx(opened, closed, cv.MORPH_CLOSE, closeKernel);

        const final = new cv.Mat();
        cv.bitwise_not(closed, final);

        const rgba = new cv.Mat();
        cv.cvtColor(final, rgba, cv.COLOR_GRAY2RGBA);

        const result = new ImageData(
          new Uint8ClampedArray(rgba.data),
          imageData.width,
          imageData.height
        );

        src.delete(); gray.delete(); inverted.delete();
        openKernel.delete(); opened.delete();
        closeKernel.delete(); closed.delete();
        final.delete(); rgba.delete();

        return result;
      } catch (e) {
        console.error("Open-close morphology error:", e);
        return null;
      }
    },
    [cvReady]
  );

  // Apply adaptive threshold
  const applyAdaptiveThreshold = useCallback(
    (imageData: ImageData, blockSize: number = 11, C: number = 2): ImageData | null => {
      if (!cvReady || typeof cv === "undefined") return null;

      try {
        const src = cv.matFromImageData(imageData);
        const gray = new cv.Mat();
        cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);

        const thresholded = new cv.Mat();
        cv.adaptiveThreshold(
          gray, thresholded, 255,
          cv.ADAPTIVE_THRESH_GAUSSIAN_C,
          cv.THRESH_BINARY,
          blockSize, C
        );

        const rgba = new cv.Mat();
        cv.cvtColor(thresholded, rgba, cv.COLOR_GRAY2RGBA);

        const result = new ImageData(
          new Uint8ClampedArray(rgba.data),
          imageData.width,
          imageData.height
        );

        src.delete(); gray.delete(); thresholded.delete(); rgba.delete();
        return result;
      } catch (e) {
        console.error("Adaptive threshold error:", e);
        return null;
      }
    },
    [cvReady]
  );

  // Apply Otsu threshold
  const applyOtsuThreshold = useCallback(
    (imageData: ImageData): ImageData | null => {
      if (!cvReady || typeof cv === "undefined") return null;

      try {
        const src = cv.matFromImageData(imageData);
        const gray = new cv.Mat();
        cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);

        // Apply Gaussian blur to reduce noise
        const blurred = new cv.Mat();
        cv.GaussianBlur(gray, blurred, new cv.Size(3, 3), 0);

        const thresholded = new cv.Mat();
        cv.threshold(blurred, thresholded, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU);

        const rgba = new cv.Mat();
        cv.cvtColor(thresholded, rgba, cv.COLOR_GRAY2RGBA);

        const result = new ImageData(
          new Uint8ClampedArray(rgba.data),
          imageData.width,
          imageData.height
        );

        src.delete(); gray.delete(); blurred.delete(); thresholded.delete(); rgba.delete();
        return result;
      } catch (e) {
        console.error("Otsu threshold error:", e);
        return null;
      }
    },
    [cvReady]
  );

  // Apply unsharp masking (sharpening for blurred images) - simplified version
  const applyUnsharpMask = useCallback(
    (imageData: ImageData, strength: number = 1.5, radius: number = 1.0): ImageData | null => {
      if (!cvReady || typeof cv === "undefined") return null;

      try {
        const src = cv.matFromImageData(imageData);
        const gray = new cv.Mat();
        cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);

        // Create blurred version
        const blurred = new cv.Mat();
        const ksize = Math.max(3, Math.floor(radius * 2) * 2 + 1);
        cv.GaussianBlur(gray, blurred, new cv.Size(ksize, ksize), radius);

        // Create sharpening kernel: [-1, -1, -1; -1, 9, -1; -1, -1, -1] with strength adjustment
        const kernel = cv.Mat.zeros(3, 3, cv.CV_32F);
        const kernelData = new Float32Array(kernel.data);
        const center = 8 + strength;
        kernelData[0] = -strength; kernelData[1] = -strength; kernelData[2] = -strength;
        kernelData[3] = -strength; kernelData[4] = center; kernelData[5] = -strength;
        kernelData[6] = -strength; kernelData[7] = -strength; kernelData[8] = -strength;

        // Apply sharpening filter
        const sharpened = new cv.Mat();
        cv.filter2D(gray, sharpened, cv.CV_8U, kernel, { x: -1, y: -1 }, 0, cv.BORDER_DEFAULT);

        const rgba = new cv.Mat();
        cv.cvtColor(sharpened, rgba, cv.COLOR_GRAY2RGBA);

        const result = new ImageData(
          new Uint8ClampedArray(rgba.data),
          imageData.width,
          imageData.height
        );

        src.delete(); gray.delete(); blurred.delete();
        kernel.delete(); sharpened.delete(); rgba.delete();
        return result;
      } catch (e) {
        console.error("Unsharp mask error:", e);
        return null;
      }
    },
    [cvReady]
  );

  // Apply Laplacian sharpening - simplified version
  const applyLaplacianSharpening = useCallback(
    (imageData: ImageData, strength: number = 0.5): ImageData | null => {
      if (!cvReady || typeof cv === "undefined") return null;

      try {
        const src = cv.matFromImageData(imageData);
        const gray = new cv.Mat();
        cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);

        // Apply Laplacian
        const laplacian = new cv.Mat();
        cv.Laplacian(gray, laplacian, cv.CV_8U, 3, 1, 0);

        // Create sharpening kernel based on Laplacian
        const kernel = cv.Mat.zeros(3, 3, cv.CV_32F);
        const kernelData = new Float32Array(kernel.data);
        const center = 1 + strength * 4;
        kernelData[0] = 0; kernelData[1] = -strength; kernelData[2] = 0;
        kernelData[3] = -strength; kernelData[4] = center; kernelData[5] = -strength;
        kernelData[6] = 0; kernelData[7] = -strength; kernelData[8] = 0;

        // Apply filter
        const sharpened = new cv.Mat();
        cv.filter2D(gray, sharpened, cv.CV_8U, kernel, { x: -1, y: -1 }, 0, cv.BORDER_DEFAULT);

        const rgba = new cv.Mat();
        cv.cvtColor(sharpened, rgba, cv.COLOR_GRAY2RGBA);

        const result = new ImageData(
          new Uint8ClampedArray(rgba.data),
          imageData.width,
          imageData.height
        );

        src.delete(); gray.delete(); laplacian.delete();
        kernel.delete(); sharpened.delete(); rgba.delete();
        return result;
      } catch (e) {
        console.error("Laplacian sharpening error:", e);
        return null;
      }
    },
    [cvReady]
  );

  // Apply high-pass filter sharpening
  const applyHighPassSharpening = useCallback(
    (imageData: ImageData, strength: number = 1.0): ImageData | null => {
      if (!cvReady || typeof cv === "undefined") return null;

      try {
        const src = cv.matFromImageData(imageData);
        const gray = new cv.Mat();
        cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);

        // Create high-pass kernel (sharpening kernel) with strength adjustment
        // [-1, -1, -1]
        // [-1,  9, -1]
        // [-1, -1, -1]
        const kernel = cv.Mat.zeros(3, 3, cv.CV_32F);
        const kernelData = new Float32Array(kernel.data);
        const center = 8 + strength;
        kernelData[0] = -strength; kernelData[1] = -strength; kernelData[2] = -strength;
        kernelData[3] = -strength; kernelData[4] = center; kernelData[5] = -strength;
        kernelData[6] = -strength; kernelData[7] = -strength; kernelData[8] = -strength;

        // Apply filter
        const sharpened = new cv.Mat();
        cv.filter2D(gray, sharpened, cv.CV_8U, kernel, { x: -1, y: -1 }, 0, cv.BORDER_DEFAULT);

        const rgba = new cv.Mat();
        cv.cvtColor(sharpened, rgba, cv.COLOR_GRAY2RGBA);

        const result = new ImageData(
          new Uint8ClampedArray(rgba.data),
          imageData.width,
          imageData.height
        );

        src.delete(); gray.delete();
        kernel.delete(); sharpened.delete(); rgba.delete();
        return result;
      } catch (e) {
        console.error("High-pass sharpening error:", e);
        return null;
      }
    },
    [cvReady]
  );

  // Extract region from image
  const extractRegion = useCallback(
    (imgElement: HTMLImageElement, x: number, y: number, w: number, h: number, targetW: number, targetH: number): ImageData | null => {
      const canvas = document.createElement("canvas");
      canvas.width = targetW;
      canvas.height = targetH;
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      if (!ctx) return null;

      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(imgElement, x, y, w, h, 0, 0, targetW, targetH);
      return ctx.getImageData(0, 0, targetW, targetH);
    },
    []
  );

  // Crop the QR code from the original image
  const cropQRCode = useCallback(
    (imgElement: HTMLImageElement, location: QRLocation, scaleX: number, scaleY: number, offsetX: number = 0, offsetY: number = 0): string | null => {
      try {
        const corners = [
          { x: location.topLeftCorner.x * scaleX + offsetX, y: location.topLeftCorner.y * scaleY + offsetY },
          { x: location.topRightCorner.x * scaleX + offsetX, y: location.topRightCorner.y * scaleY + offsetY },
          { x: location.bottomLeftCorner.x * scaleX + offsetX, y: location.bottomLeftCorner.y * scaleY + offsetY },
          { x: location.bottomRightCorner.x * scaleX + offsetX, y: location.bottomRightCorner.y * scaleY + offsetY },
        ];

        const padding = 30;
        const minX = Math.max(0, Math.min(...corners.map((c) => c.x)) - padding);
        const maxX = Math.min(imgElement.naturalWidth, Math.max(...corners.map((c) => c.x)) + padding);
        const minY = Math.max(0, Math.min(...corners.map((c) => c.y)) - padding);
        const maxY = Math.min(imgElement.naturalHeight, Math.max(...corners.map((c) => c.y)) + padding);

        const cropWidth = maxX - minX;
        const cropHeight = maxY - minY;

        const canvas = document.createElement("canvas");
        canvas.width = cropWidth;
        canvas.height = cropHeight;

        const ctx = canvas.getContext("2d");
        if (!ctx) return null;

        ctx.drawImage(imgElement, minX, minY, cropWidth, cropHeight, 0, 0, cropWidth, cropHeight);
        return canvas.toDataURL("image/png");
      } catch (e) {
        console.error("Crop error:", e);
        return null;
      }
    },
    []
  );
  // 1. Add this Sharpening Helper
  const sharpenImage = useCallback((imageData: ImageData): ImageData | null => {
    if (!cvReady || typeof cv === "undefined") return null;
    try {
      const src = cv.matFromImageData(imageData);
      const gray = new cv.Mat();
      cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);

      // Create sharpening kernel manually
      const kernel = cv.Mat.zeros(3, 3, cv.CV_32F);
      const kernelData = new Float32Array(kernel.data);
      kernelData[0] = 0; kernelData[1] = -1; kernelData[2] = 0;
      kernelData[3] = -1; kernelData[4] = 5; kernelData[5] = -1;
      kernelData[6] = 0; kernelData[7] = -1; kernelData[8] = 0;

      const filtered = new cv.Mat();
      cv.filter2D(gray, filtered, cv.CV_8U, kernel, { x: -1, y: -1 }, 0, cv.BORDER_DEFAULT);

      const rgba = new cv.Mat();
      cv.cvtColor(filtered, rgba, cv.COLOR_GRAY2RGBA);

      const result = new ImageData(new Uint8ClampedArray(rgba.data), imageData.width, imageData.height);
      src.delete(); gray.delete(); kernel.delete(); filtered.delete(); rgba.delete();
      return result;
    } catch {
      return imageData;
    }
  }, [cvReady]);

  // Detect finder patterns (corner eyes) in a QR code image
  const detectFinderPatterns = useCallback(
    (imageData: ImageData): FinderPattern[] => {
      if (!cvReady || typeof cv === "undefined") return [];

      try {
        const src = cv.matFromImageData(imageData);
        const gray = new cv.Mat();
        cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);

        // Improved Binarization: Use Adaptive Threshold
        // This handles uneven lighting and stylized QRs better than global threshold
        const binary = new cv.Mat();
        // Block size 21, C 10 usually works well for QR codes
        cv.adaptiveThreshold(gray, binary, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 25, 10);

        // Find contours with hierarchy
        const contours = new cv.MatVector();
        const hierarchy = new cv.Mat();
        cv.findContours(binary, contours, hierarchy, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE);

        const hierarchyData = hierarchy.data32S;
        const candidates: FinderPattern[] = [];

        // Analyze each contour for finder pattern characteristics
        for (let i = 0; i < contours.size(); i++) {
          const contour = contours.get(i);
          const area = cv.contourArea(contour);
          const rect = cv.boundingRect(contour);

          // Skip very small or very large contours
          // Relaxed size constraints slightly
          const imgArea = imageData.width * imageData.height;
          if (area < imgArea * 0.0005 || area > imgArea * 0.6) continue;

          // Aspect Ratio check - standard is 1.0
          // Relaxed to 0.5 - 2.0 to handle distorted or stylized eyes
          const aspectRatio = rect.width / rect.height;
          if (aspectRatio < 0.5 || aspectRatio > 2.0) continue;

          // Count nesting level
          let nestingLevel = 0;
          let childIdx = hierarchyData[i * 4 + 2]; // first_child

          while (childIdx !== -1 && nestingLevel < 10) {
            nestingLevel++;
            childIdx = hierarchyData[childIdx * 4 + 2];
          }

          // Count parent levels
          let parentLevel = 0;
          let parentIdx = hierarchyData[i * 4 + 3]; // parent
          while (parentIdx !== -1 && parentLevel < 10) {
            parentLevel++;
            parentIdx = hierarchyData[parentIdx * 4 + 3];
          }

          // Finder Logic:
          // We want the OUTERMOST contour (parentLevel === 0).
          // We removed strict 'nestingLevel >= 1' check to allow detecting solid/stylized eyes.
          // However, we record nestingLevel to prioritize nested ones later if possible.
          if (parentLevel === 0) {
            candidates.push({
              x: rect.x,
              y: rect.y,
              width: rect.width,
              height: rect.height,
              centerX: rect.x + rect.width / 2,
              centerY: rect.y + rect.height / 2,
              area: rect.width * rect.height,
              nestingLevel,
            });
          }
        }

        // Cleanup OpenCV objects
        src.delete();
        gray.delete();
        binary.delete();
        contours.delete();
        hierarchy.delete();

        // Sort by Area DESC initially
        candidates.sort((a, b) => b.area - a.area);

        // Group nearby candidates (same finder pattern detected multiple times)
        const grouped: FinderPattern[] = [];
        for (const c of candidates) {
          let merged = false;
          for (const g of grouped) {
            const dist = Math.sqrt((c.centerX - g.centerX) ** 2 + (c.centerY - g.centerY) ** 2);
            // If centers are close (relative to size), they're the same pattern
            if (dist < Math.max(c.width, g.width) * 0.5) {
              // Keep the one with higher nesting level (more likely to be actual finder)
              // Or if equal, keep larger area
              if (c.nestingLevel > g.nestingLevel || (c.nestingLevel === g.nestingLevel && c.area > g.area)) {
                Object.assign(g, c);
              }
              merged = true;
              break;
            }
          }
          if (!merged) {
            grouped.push({ ...c });
          }
        }

        // Find the best triplet that forms a right angle
        if (grouped.length < 3) {
          return grouped; // Return whatever we found
        }

        let bestTriplet: FinderPattern[] = [];
        let bestScore = -1;

        // Limiting to top 12 to find a triplet to avoid perf issues
        const topCandidates = grouped.slice(0, Math.min(12, grouped.length));

        for (let i = 0; i < topCandidates.length - 2; i++) {
          for (let j = i + 1; j < topCandidates.length - 1; j++) {
            for (let k = j + 1; k < topCandidates.length; k++) {
              const p1 = topCandidates[i];
              const p2 = topCandidates[j];
              const p3 = topCandidates[k];

              // Check if sizes are roughly similar
              const sizes = [p1.area, p2.area, p3.area].sort((a, b) => a - b);
              const sizeRatio = sizes[0] / sizes[2];
              if (sizeRatio < 0.2) continue; // Relaxed from 0.3

              // Calculate distances between all pairs
              const d12 = Math.sqrt((p1.centerX - p2.centerX) ** 2 + (p1.centerY - p2.centerY) ** 2);
              const d13 = Math.sqrt((p1.centerX - p3.centerX) ** 2 + (p1.centerY - p3.centerY) ** 2);
              const d23 = Math.sqrt((p2.centerX - p3.centerX) ** 2 + (p2.centerY - p3.centerY) ** 2);

              const distances = [
                { d: d12, p: [p1, p2, p3] },
                { d: d13, p: [p1, p3, p2] },
                { d: d23, p: [p2, p3, p1] },
              ].sort((a, b) => b.d - a.d); // Longest first (hypotenuse)

              const diagonal = distances[0].d;
              const side1 = distances[1].d;
              const side2 = distances[2].d;

              // Check right-angle property: c^2 approx a^2 + b^2
              const expectedDiagonal = Math.sqrt(side1 * side1 + side2 * side2);
              const diagonalError = Math.abs(diagonal - expectedDiagonal) / expectedDiagonal;

              // Isosceles check: side1 approx side2
              const sideRatio = Math.min(side1, side2) / Math.max(side1, side2);

              // Scoring:
              // - Low diagonal error (right angle)
              // - High side ratio (equal sides)
              // - High size ratio (equal pattern sizes)
              // - Bonus for nesting
              const nestingBonus = (p1.nestingLevel + p2.nestingLevel + p3.nestingLevel) * 20;

              const score =
                sizeRatio * 100 +
                (1 - diagonalError) * 100 +
                sideRatio * 50 +
                nestingBonus;

              // Relaxed checks: score > bestScore
              if (diagonalError < 0.35 && sideRatio > 0.4 && score > bestScore) {
                bestScore = score;
                bestTriplet = [p1, p2, p3];
              }
            }
          }
        }

        if (bestTriplet.length === 3) {
          return bestTriplet;
        }

        // Fallback: If no perfect triplet found, return top candidates
        // User wants to see "whatever corner eyes detected"
        // Return top 6 to give more visibility into potential patterns
        return grouped.slice(0, 6);
      } catch (e) {
        console.error("Finder pattern detection error:", e);
        return [];
      }
    },
    [cvReady]
  );

  // Enhanced finder pattern detection that handles stylized QRs better
  const detectFinderPatternsEnhanced = useCallback(
    (imageData: ImageData): { patterns: FinderPattern[]; moduleSize: number; qrBounds: { x: number; y: number; width: number; height: number } | null } => {
      if (!cvReady || typeof cv === "undefined") return { patterns: [], moduleSize: 0, qrBounds: null };

      try {
        const src = cv.matFromImageData(imageData);
        const gray = new cv.Mat();
        cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);

        // Try multiple binarization strategies to handle different QR styles
        const binaryMats: CVMat[] = [];

        // Strategy 1: Adaptive threshold with different block sizes
        for (const blockSize of [15, 21, 31, 41]) {
          const binary = new cv.Mat();
          cv.adaptiveThreshold(gray, binary, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, blockSize, 10);
          binaryMats.push(binary);
        }

        // Strategy 2: Otsu threshold
        const otsu = new cv.Mat();
        cv.threshold(gray, otsu, 0, 255, cv.THRESH_BINARY_INV | cv.THRESH_OTSU);
        binaryMats.push(otsu);

        // Strategy 3: Multiple fixed thresholds
        for (const thresh of [100, 127, 150]) {
          const fixed = new cv.Mat();
          cv.threshold(gray, fixed, thresh, 255, cv.THRESH_BINARY_INV);
          binaryMats.push(fixed);
        }

        let allCandidates: FinderPattern[] = [];
        const imgArea = imageData.width * imageData.height;

        // Process each binarization result
        for (const binary of binaryMats) {
          const contours = new cv.MatVector();
          const hierarchy = new cv.Mat();
          cv.findContours(binary, contours, hierarchy, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE);

          const hierarchyData = hierarchy.data32S;

          for (let i = 0; i < contours.size(); i++) {
            const contour = contours.get(i);
            const area = cv.contourArea(contour);
            const rect = cv.boundingRect(contour);

            // Size constraints - finder patterns are typically 7x7 modules
            // They should be between 0.05% and 30% of the image
            if (area < imgArea * 0.0003 || area > imgArea * 0.35) continue;

            // Aspect ratio - should be roughly square (allow 0.4-2.5 for stylized)
            const aspectRatio = rect.width / rect.height;
            if (aspectRatio < 0.4 || aspectRatio > 2.5) continue;

            // Check squareness of bounding box vs area (fill ratio)
            const fillRatio = area / (rect.width * rect.height);
            // For standard patterns, fill should be around 0.6-0.9
            // For stylized (circles, rounded), fill can be lower

            // Count nesting levels (children)
            let nestingLevel = 0;
            let childIdx = hierarchyData[i * 4 + 2];
            while (childIdx !== -1 && nestingLevel < 10) {
              nestingLevel++;
              childIdx = hierarchyData[childIdx * 4 + 2];
            }

            // Count parent levels
            let parentLevel = 0;
            let parentIdx = hierarchyData[i * 4 + 3];
            while (parentIdx !== -1 && parentLevel < 10) {
              parentLevel++;
              parentIdx = hierarchyData[parentIdx * 4 + 3];
            }

            // We want outer contours (parent level 0) or first-level nested
            if (parentLevel <= 1) {
              // Check if this looks like a finder pattern
              // Standard patterns have nested structures, but stylized may not
              const isLikelyFinder = nestingLevel >= 1 || (fillRatio > 0.5 && fillRatio < 0.95);

              if (isLikelyFinder || parentLevel === 0) {
                allCandidates.push({
                  x: rect.x,
                  y: rect.y,
                  width: rect.width,
                  height: rect.height,
                  centerX: rect.x + rect.width / 2,
                  centerY: rect.y + rect.height / 2,
                  area: rect.width * rect.height,
                  nestingLevel,
                  isStandard: nestingLevel >= 2 // Standard patterns have 3 levels of nesting
                });
              }
            }
          }

          contours.delete();
          hierarchy.delete();
        }

        // Cleanup binary mats
        for (const mat of binaryMats) {
          mat.delete();
        }
        src.delete();
        gray.delete();

        // Group nearby candidates from different strategies
        const grouped: FinderPattern[] = [];
        for (const c of allCandidates) {
          let merged = false;
          for (const g of grouped) {
            const dist = Math.sqrt((c.centerX - g.centerX) ** 2 + (c.centerY - g.centerY) ** 2);
            if (dist < Math.max(c.width, g.width) * 0.6) {
              // Keep the one with higher nesting level (more likely actual finder)
              if (c.nestingLevel > g.nestingLevel ||
                  (c.nestingLevel === g.nestingLevel && c.area > g.area)) {
                Object.assign(g, c);
              }
              merged = true;
              break;
            }
          }
          if (!merged) {
            grouped.push({ ...c });
          }
        }

        // Sort by area (larger first) then by nesting level
        grouped.sort((a, b) => {
          if (Math.abs(a.nestingLevel - b.nestingLevel) >= 2) {
            return b.nestingLevel - a.nestingLevel;
          }
          return b.area - a.area;
        });

        // Find best triplet forming a right-angle isosceles triangle
        let bestTriplet: FinderPattern[] = [];
        let bestScore = -1;
        let estimatedModuleSize = 0;

        const topCandidates = grouped.slice(0, Math.min(15, grouped.length));

        for (let i = 0; i < topCandidates.length - 2; i++) {
          for (let j = i + 1; j < topCandidates.length - 1; j++) {
            for (let k = j + 1; k < topCandidates.length; k++) {
              const p1 = topCandidates[i];
              const p2 = topCandidates[j];
              const p3 = topCandidates[k];

              // Check size similarity
              const sizes = [p1.area, p2.area, p3.area].sort((a, b) => a - b);
              const sizeRatio = sizes[0] / sizes[2];
              if (sizeRatio < 0.15) continue;

              // Calculate distances
              const d12 = Math.sqrt((p1.centerX - p2.centerX) ** 2 + (p1.centerY - p2.centerY) ** 2);
              const d13 = Math.sqrt((p1.centerX - p3.centerX) ** 2 + (p1.centerY - p3.centerY) ** 2);
              const d23 = Math.sqrt((p2.centerX - p3.centerX) ** 2 + (p2.centerY - p3.centerY) ** 2);

              const distances = [
                { d: d12, corners: [p3, p1, p2] },
                { d: d13, corners: [p2, p1, p3] },
                { d: d23, corners: [p1, p2, p3] }
              ].sort((a, b) => b.d - a.d);

              const diagonal = distances[0].d;
              const side1 = distances[1].d;
              const side2 = distances[2].d;

              // Check right-angle (Pythagorean theorem)
              const expectedDiagonal = Math.sqrt(side1 * side1 + side2 * side2);
              const diagonalError = Math.abs(diagonal - expectedDiagonal) / expectedDiagonal;

              // Check if sides are roughly equal (isosceles)
              const sideRatio = Math.min(side1, side2) / Math.max(side1, side2);

              // Calculate score
              const nestingBonus = (p1.nestingLevel + p2.nestingLevel + p3.nestingLevel) * 25;
              const score =
                sizeRatio * 100 +
                (1 - diagonalError) * 150 +
                sideRatio * 80 +
                nestingBonus;

              if (diagonalError < 0.4 && sideRatio > 0.35 && score > bestScore) {
                bestScore = score;
                // distances[0].corners[0] is the corner opposite to the diagonal (top-left in standard orientation)
                const [topLeft, p1c, p2c] = distances[0].corners;

                // Determine which is top-right and which is bottom-left
                // Top-right has higher x, bottom-left has higher y relative to top-left
                let topRight: FinderPattern, bottomLeft: FinderPattern;
                if ((p1c.centerX - topLeft.centerX) > (p2c.centerX - topLeft.centerX)) {
                  topRight = p1c;
                  bottomLeft = p2c;
                } else {
                  topRight = p2c;
                  bottomLeft = p1c;
                }

                topLeft.position = 'top-left';
                topRight.position = 'top-right';
                bottomLeft.position = 'bottom-left';

                bestTriplet = [topLeft, topRight, bottomLeft];

                // Estimate module size: finder pattern is 7 modules wide
                const avgFinderSize = (Math.sqrt(topLeft.area) + Math.sqrt(topRight.area) + Math.sqrt(bottomLeft.area)) / 3;
                estimatedModuleSize = avgFinderSize / 7;
              }
            }
          }
        }

        // Calculate QR bounds from finder patterns
        let qrBounds = null;
        if (bestTriplet.length === 3) {
          const [tl, tr, bl] = bestTriplet;
          // QR bounds: from top-left to bottom-right (estimated)
          const minX = Math.min(tl.x, bl.x) - estimatedModuleSize * 2;
          const minY = Math.min(tl.y, tr.y) - estimatedModuleSize * 2;
          const maxX = Math.max(tr.x + tr.width, tl.x + tl.width) + estimatedModuleSize * 2;
          const maxY = Math.max(bl.y + bl.height, tl.y + tl.height) + estimatedModuleSize * 2;

          // Estimate the bottom-right corner
          const brX = tr.centerX + (bl.centerX - tl.centerX);
          const brY = bl.centerY + (tr.centerY - tl.centerY);

          const width = Math.max(maxX - minX, brX - minX + estimatedModuleSize * 7);
          const height = Math.max(maxY - minY, brY - minY + estimatedModuleSize * 7);

          qrBounds = {
            x: Math.max(0, minX),
            y: Math.max(0, minY),
            width: Math.min(width, imageData.width - Math.max(0, minX)),
            height: Math.min(height, imageData.height - Math.max(0, minY))
          };
        }

        if (bestTriplet.length === 3) {
          return { patterns: bestTriplet, moduleSize: estimatedModuleSize, qrBounds };
        }

        // Fallback: return top candidates
        return { patterns: grouped.slice(0, 6), moduleSize: 0, qrBounds: null };
      } catch (e) {
        console.error("Enhanced finder pattern detection error:", e);
        return { patterns: [], moduleSize: 0, qrBounds: null };
      }
    },
    [cvReady]
  );

  // Create mask for corner eyes (to exclude them from morphology)
  const createCornerEyesMask = useCallback(
    (imageData: ImageData, patterns: FinderPattern[], padding: number = 0): ImageData => {
      const canvas = document.createElement("canvas");
      canvas.width = imageData.width;
      canvas.height = imageData.height;
      const ctx = canvas.getContext("2d");
      if (!ctx) return new ImageData(imageData.width, imageData.height);

      // Start with black (masked)
      ctx.fillStyle = "black";
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      // Mark corner eye regions as white (to preserve)
      ctx.fillStyle = "white";
      for (const fp of patterns) {
        const pad = padding + Math.max(fp.width, fp.height) * 0.2;
        const x = Math.max(0, fp.x - pad);
        const y = Math.max(0, fp.y - pad);
        const w = Math.min(fp.width + pad * 2, canvas.width - x);
        const h = Math.min(fp.height + pad * 2, canvas.height - y);
        ctx.fillRect(x, y, w, h);
      }

      return ctx.getImageData(0, 0, canvas.width, canvas.height);
    },
    []
  );

  // Remove corner eyes from QR image (set to white/background)
  const removeCornerEyes = useCallback(
    (imageData: ImageData, patterns: FinderPattern[], bgColor: [number, number, number] = [255, 255, 255]): ImageData => {
      const data = new Uint8ClampedArray(imageData.data);

      for (const fp of patterns) {
        const padding = Math.max(fp.width, fp.height) * 0.15;
        const x1 = Math.max(0, Math.floor(fp.x - padding));
        const y1 = Math.max(0, Math.floor(fp.y - padding));
        const x2 = Math.min(imageData.width, Math.ceil(fp.x + fp.width + padding));
        const y2 = Math.min(imageData.height, Math.ceil(fp.y + fp.height + padding));

        for (let y = y1; y < y2; y++) {
          for (let x = x1; x < x2; x++) {
            const idx = (y * imageData.width + x) * 4;
            data[idx] = bgColor[0];
            data[idx + 1] = bgColor[1];
            data[idx + 2] = bgColor[2];
            data[idx + 3] = 255;
          }
        }
      }

      return new ImageData(data, imageData.width, imageData.height);
    },
    []
  );

  // Generate standard QR finder pattern (corner eye)
  const drawStandardFinderPattern = useCallback(
    (ctx: CanvasRenderingContext2D, x: number, y: number, size: number, fgColor: string = "#000000", bgColor: string = "#FFFFFF") => {
      const moduleSize = size / 7;

      // Outer black 7x7 square
      ctx.fillStyle = fgColor;
      ctx.fillRect(x, y, size, size);

      // Inner white 5x5 square
      ctx.fillStyle = bgColor;
      ctx.fillRect(x + moduleSize, y + moduleSize, moduleSize * 5, moduleSize * 5);

      // Center black 3x3 square
      ctx.fillStyle = fgColor;
      ctx.fillRect(x + moduleSize * 2, y + moduleSize * 2, moduleSize * 3, moduleSize * 3);
    },
    []
  );

  // Create image with standard corner eyes at detected positions
  const createStandardCornerEyes = useCallback(
    (width: number, height: number, patterns: FinderPattern[], bgColor: string = "#FFFFFF", fgColor: string = "#000000"): ImageData => {
      const canvas = document.createElement("canvas");
      canvas.width = width;
      canvas.height = height;
      const ctx = canvas.getContext("2d");
      if (!ctx) return new ImageData(width, height);

      // Fill with background color (transparent for compositing)
      ctx.clearRect(0, 0, width, height);

      // Draw standard finder pattern at each detected position
      for (const fp of patterns) {
        const size = Math.max(fp.width, fp.height);
        const padding = size * 0.15;
        drawStandardFinderPattern(ctx, fp.x - padding, fp.y - padding, size + padding * 2, fgColor, bgColor);
      }

      return ctx.getImageData(0, 0, width, height);
    },
    [drawStandardFinderPattern]
  );

  // Convert image to standard QR colors (white bg, black fg)
  const convertToStandardColors = useCallback(
    (imageData: ImageData): ImageData => {
      if (!cvReady || typeof cv === "undefined") return imageData;

      try {
        const src = cv.matFromImageData(imageData);
        const gray = new cv.Mat();
        cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);

        // Use Otsu to find optimal threshold
        const binary = new cv.Mat();
        cv.threshold(gray, binary, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU);

        const rgba = new cv.Mat();
        cv.cvtColor(binary, rgba, cv.COLOR_GRAY2RGBA);

        const result = new ImageData(
          new Uint8ClampedArray(rgba.data),
          imageData.width,
          imageData.height
        );

        src.delete(); gray.delete(); binary.delete(); rgba.delete();
        return result;
      } catch (e) {
        console.error("Color conversion error:", e);
        return imageData;
      }
    },
    [cvReady]
  );

  // Apply morphology ONLY to dots (not to corner eyes)
  const applyMorphologyToDots = useCallback(
    (imageData: ImageData, patterns: FinderPattern[], kSize: number): ImageData | null => {
      if (!cvReady || typeof cv === "undefined") return null;

      try {
        // First convert to grayscale and binary
        const src = cv.matFromImageData(imageData);
        const gray = new cv.Mat();
        cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);

        // Binarize
        const binary = new cv.Mat();
        cv.threshold(gray, binary, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU);

        // Create a mask where corner eyes are white (to be preserved)
        const maskCanvas = document.createElement("canvas");
        maskCanvas.width = imageData.width;
        maskCanvas.height = imageData.height;
        const maskCtx = maskCanvas.getContext("2d");
        if (!maskCtx) {
          src.delete(); gray.delete(); binary.delete();
          return null;
        }

        // Black background (0 = apply morphology)
        maskCtx.fillStyle = "black";
        maskCtx.fillRect(0, 0, maskCanvas.width, maskCanvas.height);

        // White corner eye regions (255 = preserve original)
        maskCtx.fillStyle = "white";
        for (const fp of patterns) {
          const padding = Math.max(fp.width, fp.height) * 0.2;
          maskCtx.fillRect(
            fp.x - padding,
            fp.y - padding,
            fp.width + padding * 2,
            fp.height + padding * 2
          );
        }

        const maskData = maskCtx.getImageData(0, 0, maskCanvas.width, maskCanvas.height);
        const maskMat = cv.matFromImageData(maskData);
        const maskGray = new cv.Mat();
        cv.cvtColor(maskMat, maskGray, cv.COLOR_RGBA2GRAY);

        // Apply morphology to the entire image
        const inverted = new cv.Mat();
        cv.bitwise_not(binary, inverted);

        const kernel = cv.getStructuringElement(
          cv.MORPH_ELLIPSE,
          new cv.Size(kSize, kSize)
        );

        const morphed = new cv.Mat();
        cv.morphologyEx(inverted, morphed, cv.MORPH_CLOSE, kernel);

        const morphedBack = new cv.Mat();
        cv.bitwise_not(morphed, morphedBack);

        // Composite: use original for masked areas, morphed for rest
        const result = new cv.Mat();
        morphedBack.copyTo(result);

        // Copy original corner eye pixels where mask is white
        for (let y = 0; y < imageData.height; y++) {
          for (let x = 0; x < imageData.width; x++) {
            const maskVal = maskGray.data[y * imageData.width + x];
            if (maskVal > 127) {
              // Copy original binary value
              result.data[y * imageData.width + x] = binary.data[y * imageData.width + x];
            }
          }
        }

        const rgba = new cv.Mat();
        cv.cvtColor(result, rgba, cv.COLOR_GRAY2RGBA);

        const outputData = new ImageData(
          new Uint8ClampedArray(rgba.data),
          imageData.width,
          imageData.height
        );

        // Cleanup
        src.delete(); gray.delete(); binary.delete();
        maskMat.delete(); maskGray.delete();
        inverted.delete(); kernel.delete();
        morphed.delete(); morphedBack.delete();
        result.delete(); rgba.delete();

        return outputData;
      } catch (e) {
        console.error("Morphology to dots error:", e);
        return null;
      }
    },
    [cvReady]
  );

  // Merge processed dots with standard corner eyes
  const mergeDotsWithStandardCorners = useCallback(
    (dotsImage: ImageData, patterns: FinderPattern[]): ImageData => {
      const canvas = document.createElement("canvas");
      canvas.width = dotsImage.width;
      canvas.height = dotsImage.height;
      const ctx = canvas.getContext("2d");
      if (!ctx) return dotsImage;

      // Draw the processed dots image
      ctx.putImageData(dotsImage, 0, 0);

      // Draw standard corner eyes on top
      for (const fp of patterns) {
        const size = Math.max(fp.width, fp.height);
        const padding = size * 0.15;
        drawStandardFinderPattern(ctx, fp.x - padding, fp.y - padding, size + padding * 2, "#000000", "#FFFFFF");
      }

      return ctx.getImageData(0, 0, canvas.width, canvas.height);
    },
    [drawStandardFinderPattern]
  );

  // Main preprocessing pipeline
  const preprocessQRImage = useCallback(
    async (imageData: ImageData, kSize: number): Promise<PreprocessedQR | null> => {
      const previews: PreprocessingPreview[] = [];

      // Step 0: Store original
      previews.push({
        step: "Original",
        imageUrl: imageDataToUrl(imageData),
        description: "Original uploaded image"
      });

      // Step 1: Flatten transparency and convert to standard colors
      addLog("Preprocessing: Converting to standard colors...");
      let standardized = flattenTransparency(imageData);
      standardized = convertToStandardColors(standardized);
      previews.push({
        step: "Standardized",
        imageUrl: imageDataToUrl(standardized),
        description: "Converted to white background, black foreground"
      });

      // Step 2: Detect corner eyes
      addLog("Preprocessing: Detecting corner eyes...");
      const { patterns, moduleSize, qrBounds } = detectFinderPatternsEnhanced(standardized);

      if (patterns.length < 3) {
        addLog(`⚠ Only found ${patterns.length} corner eye(s), trying with original patterns...`);
        // Fall back to basic detection
        const basicPatterns = detectFinderPatterns(standardized);
        if (basicPatterns.length >= 3) {
          patterns.splice(0, patterns.length, ...basicPatterns);
        }
      }

      addLog(`👁️ Detected ${patterns.length} corner eye(s)`);

      if (patterns.length === 0) {
        addLog("⚠ No corner eyes detected, skipping advanced preprocessing");
        return null;
      }

      // Step 3: Create corner eyes mask (for visualization)
      const cornerMask = createCornerEyesMask(standardized, patterns);
      previews.push({
        step: "Corner Mask",
        imageUrl: imageDataToUrl(cornerMask),
        description: "Mask showing detected corner eye regions"
      });

      // Step 4: Remove corner eyes from image
      addLog("Preprocessing: Removing corner eyes...");
      const dotsOnly = removeCornerEyes(standardized, patterns);
      previews.push({
        step: "Dots Only",
        imageUrl: imageDataToUrl(dotsOnly),
        description: "QR with corner eyes removed (data dots only)"
      });
      setDotsOnlyPreview(imageDataToUrl(dotsOnly));

      // Step 5: Apply morphology ONLY to dots
      addLog(`Preprocessing: Applying morphology (kernel ${kSize}) to dots only...`);
      const morphedDots = applyMorphologyToDots(standardized, patterns, kSize);
      if (morphedDots) {
        previews.push({
          step: "Morphed Dots",
          imageUrl: imageDataToUrl(morphedDots),
          description: `Morphology applied to dots only (kernel ${kSize}×${kSize})`
        });
      }

      // Step 6: Create standard corner eyes
      addLog("Preprocessing: Creating standard corner eyes...");
      const standardCorners = createStandardCornerEyes(standardized.width, standardized.height, patterns);
      previews.push({
        step: "Standard Corners",
        imageUrl: imageDataToUrl(standardCorners),
        description: "Standard QR corner eye patterns"
      });
      setStandardCornersPreview(imageDataToUrl(standardCorners));

      // Step 7: Merge processed dots with standard corners
      addLog("Preprocessing: Merging dots with standard corners...");
      const dotsToMerge = morphedDots || dotsOnly;
      const merged = mergeDotsWithStandardCorners(dotsToMerge, patterns);
      previews.push({
        step: "Merged",
        imageUrl: imageDataToUrl(merged),
        description: "Final: processed dots + standard corner eyes"
      });
      setMergedPreview(imageDataToUrl(merged));

      // Step 8: Add quiet zone
      addLog("Preprocessing: Adding quiet zone...");
      const withQuietZone = addQuietZone(merged, 40);
      previews.push({
        step: "With Quiet Zone",
        imageUrl: imageDataToUrl(withQuietZone),
        description: "Added quiet zone (white border) for better detection"
      });

      setPreprocessingPreviews(previews);

      return {
        processedImageData: withQuietZone,
        dotsOnlyImageData: dotsOnly,
        cornerEyesMask: cornerMask,
        standardCornersImageData: standardCorners,
        previews,
        detectedPatterns: patterns,
        moduleSize,
        qrSize: qrBounds ? Math.max(qrBounds.width, qrBounds.height) : 0
      };
    },
    [cvReady, addLog, imageDataToUrl, flattenTransparency, convertToStandardColors,
     detectFinderPatternsEnhanced, detectFinderPatterns, createCornerEyesMask,
     removeCornerEyes, applyMorphologyToDots, createStandardCornerEyes,
     mergeDotsWithStandardCorners, addQuietZone]
  );

  // Extract corner eyes from image and create two previews:
  // 1. QR with highlighted corner eye locations
  // 2. Individual corner eyes extracted separately
  const extractCornerEyes = useCallback(
    (imageData: ImageData, finderPatterns: FinderPattern[]): { qrWithEyes: string | null; individualEyes: string | null } => {
      if (finderPatterns.length === 0) return { qrWithEyes: null, individualEyes: null };

      // Create a temporary canvas with the original image
      const sourceCanvas = document.createElement("canvas");
      sourceCanvas.width = imageData.width;
      sourceCanvas.height = imageData.height;
      const sourceCtx = sourceCanvas.getContext("2d");
      if (!sourceCtx) return { qrWithEyes: null, individualEyes: null };
      sourceCtx.putImageData(imageData, 0, 0);

      // ============================================================
      // PREVIEW 1: QR image with highlighted corner eye locations
      // ============================================================
      const qrCanvas = document.createElement("canvas");
      qrCanvas.width = imageData.width;
      qrCanvas.height = imageData.height;
      const qrCtx = qrCanvas.getContext("2d");
      if (!qrCtx) return { qrWithEyes: null, individualEyes: null };

      // Draw the original image
      qrCtx.drawImage(sourceCanvas, 0, 0);

      // Draw highlight boxes/circles around each detected corner eye
      finderPatterns.forEach((fp, index) => {
        const colors = ["#ef4444", "#22c55e", "#3b82f6"]; // Red, Green, Blue for each eye
        const color = colors[index % colors.length];
        const padding = Math.max(fp.width, fp.height) * 0.15;

        // Draw outer glow effect
        qrCtx.shadowColor = color;
        qrCtx.shadowBlur = 10;
        qrCtx.strokeStyle = color;
        qrCtx.lineWidth = 4;

        // Draw CIRCLE around the corner eye
        qrCtx.beginPath();
        const centerX = fp.x + fp.width / 2;
        const centerY = fp.y + fp.height / 2;
        // Radius should cover the corners, so use hypotenuse of half-width/height
        const radius = Math.sqrt((fp.width / 2) ** 2 + (fp.height / 2) ** 2) * 1.2;

        qrCtx.arc(centerX, centerY, radius, 0, 2 * Math.PI);
        qrCtx.stroke();

        // Reset shadow
        qrCtx.shadowBlur = 0;

        // Add eye number label
        qrCtx.font = "bold 16px sans-serif";
        qrCtx.fillStyle = "white";
        qrCtx.strokeStyle = color;
        qrCtx.lineWidth = 3;
        const label = `Eye ${index + 1}`;
        qrCtx.strokeText(label, centerX - 15, fp.y - padding - 8);
        qrCtx.fillText(label, centerX - 15, fp.y - padding - 8);
      });

      const qrWithEyes = qrCanvas.toDataURL("image/png");

      // ============================================================
      // PREVIEW 2: Individual corner eyes extracted separately
      // ============================================================
      const eyeSize = 120; // Size for each extracted eye
      const gap = 15;
      const outerPadding = 15;

      const eyesCanvas = document.createElement("canvas");
      eyesCanvas.width = finderPatterns.length * eyeSize + (finderPatterns.length - 1) * gap + outerPadding * 2;
      eyesCanvas.height = eyeSize + outerPadding * 2 + 30; // Extra space for labels
      const eyesCtx = eyesCanvas.getContext("2d");
      if (!eyesCtx) return { qrWithEyes, individualEyes: null };

      // Fill background with gradient
      const gradient = eyesCtx.createLinearGradient(0, 0, 0, eyesCanvas.height);
      gradient.addColorStop(0, "#1e293b");
      gradient.addColorStop(1, "#0f172a");
      eyesCtx.fillStyle = gradient;
      eyesCtx.fillRect(0, 0, eyesCanvas.width, eyesCanvas.height);

      // Draw each corner eye separately
      finderPatterns.forEach((fp, index) => {
        const colors = ["#ef4444", "#22c55e", "#3b82f6"];
        const color = colors[index % colors.length];
        const destX = outerPadding + index * (eyeSize + gap);
        const destY = outerPadding;

        // Calculate source region with padding to capture full eye shape
        const srcPadding = Math.max(fp.width, fp.height) * 0.25;
        const srcX = Math.max(0, fp.x - srcPadding);
        const srcY = Math.max(0, fp.y - srcPadding);
        const srcWidth = Math.min(fp.width + srcPadding * 2, imageData.width - srcX);
        const srcHeight = Math.min(fp.height + srcPadding * 2, imageData.height - srcY);

        // Draw colored border/glow
        eyesCtx.shadowColor = color;
        eyesCtx.shadowBlur = 8;
        eyesCtx.strokeStyle = color;
        eyesCtx.lineWidth = 3;
        eyesCtx.strokeRect(destX - 2, destY - 2, eyeSize + 4, eyeSize + 4);
        eyesCtx.shadowBlur = 0;

        // Draw white background for eye
        eyesCtx.fillStyle = "white";
        eyesCtx.fillRect(destX, destY, eyeSize, eyeSize);

        // Draw the extracted eye
        eyesCtx.drawImage(
          sourceCanvas,
          srcX, srcY, srcWidth, srcHeight,
          destX, destY, eyeSize, eyeSize
        );

        // Add label below
        eyesCtx.font = "bold 11px sans-serif";
        eyesCtx.fillStyle = color;
        eyesCtx.textAlign = "center";
        eyesCtx.fillText(`Eye ${index + 1}`, destX + eyeSize / 2, destY + eyeSize + 16);

        // Add size info
        eyesCtx.font = "9px sans-serif";
        eyesCtx.fillStyle = "#64748b";
        eyesCtx.fillText(`${Math.round(fp.width)}×${Math.round(fp.height)}px`, destX + eyeSize / 2, destY + eyeSize + 28);
        eyesCtx.textAlign = "left";
      });

      const individualEyes = eyesCanvas.toDataURL("image/png");

      return { qrWithEyes, individualEyes };
    },
    []
  );

  // 2. Updated Strategy Logic - Comprehensive detection for ALL QR types
  const detectAndCropQR = useCallback(
    async (imgElement: HTMLImageElement): Promise<QRResult | null> => {
      const naturalWidth = imgElement.naturalWidth;
      const naturalHeight = imgElement.naturalHeight;
      if (!naturalWidth || !naturalHeight) return null;

      abortRef.current = false;
      setProcessingLog([]);
      setCurrentStrategy("");
      setStrategiesCompleted([]);

      // Helper to yield to browser for UI updates
      const yieldToUI = () => new Promise<void>(r => setTimeout(r, 10));

      const createResult = (
        decoded: { data: string; location: QRLocation },
        scaleX: number,
        scaleY: number,
        offsetX: number,
        offsetY: number,
        strategy: string,
        processedData?: ImageData
      ): QRResult => {
        // Save the processed image for display
        if (processedData) {
          setProcessedImageUrl(imageDataToUrl(processedData));
        }
        return {
          data: decoded.data,
          location: decoded.location,
          croppedImageUrl: cropQRCode(imgElement, decoded.location, scaleX, scaleY, offsetX, offsetY),
          processedImageUrl: processedData ? imageDataToUrl(processedData) : null,
          strategy,
        };
      };

      // ============ STRATEGY P: PREPROCESSING PIPELINE (FIRST) ============
      // Detects corner eyes, removes them, applies morphology to dots only,
      // replaces with standard corners, adds quiet zone
      addLog("Strategy P: Advanced preprocessing pipeline...");
      await yieldToUI();
      {
        const baseImageData = extractRegion(imgElement, 0, 0, naturalWidth, naturalHeight,
          Math.min(naturalWidth, 1500), Math.min(naturalHeight, 1500));

        if (baseImageData && cvReady) {
          try {
            // Run the preprocessing pipeline
            const preprocessed = await preprocessQRImage(baseImageData, kernelSize);

            if (preprocessed && preprocessed.detectedPatterns.length >= 3) {
              addLog(`  - Preprocessing found ${preprocessed.detectedPatterns.length} corner eyes`);
              setDetectedFinderPatterns(preprocessed.detectedPatterns);

              // Extract corner eyes preview
              const { qrWithEyes, individualEyes } = extractCornerEyes(baseImageData, preprocessed.detectedPatterns);
              setQrWithEyesPreview(qrWithEyes);
              setCornerEyesPreview(individualEyes);

              const scaleX = naturalWidth / baseImageData.width;
              const scaleY = naturalHeight / baseImageData.height;

              // Account for quiet zone padding (40 pixels added)
              const quietZonePadding = 40;
              const adjustedScaleX = naturalWidth / (preprocessed.processedImageData.width - quietZonePadding * 2);
              const adjustedScaleY = naturalHeight / (preprocessed.processedImageData.height - quietZonePadding * 2);
              const offsetX = -quietZonePadding * adjustedScaleX;
              const offsetY = -quietZonePadding * adjustedScaleY;

              // Try to decode the preprocessed image
              let decoded = tryDecode(preprocessed.processedImageData, "preprocessed-with-standard-corners");
              if (decoded) {
                addLog("✓ Decoded with preprocessing pipeline!");
                return createResult(decoded, adjustedScaleX, adjustedScaleY, offsetX, offsetY,
                  "Preprocessing (standard corners + morphed dots)", preprocessed.processedImageData);
              }

              // Try different morphology kernels on the preprocessed base
              for (const k of [kernelSize, 7, 11, 15, 19, 23, 27]) {
                if (abortRef.current) return null;

                const morphedDots = applyMorphologyToDots(flattenTransparency(baseImageData), preprocessed.detectedPatterns, k);
                if (morphedDots) {
                  const merged = mergeDotsWithStandardCorners(morphedDots, preprocessed.detectedPatterns);
                  const withQuiet = addQuietZone(merged, 40);

                  decoded = tryDecode(withQuiet, `preprocessed-morph-k${k}`);
                  if (decoded) {
                    addLog(`✓ Decoded with preprocessing + morphology k=${k}!`);
                    return createResult(decoded, adjustedScaleX, adjustedScaleY, offsetX, offsetY,
                      `Preprocessing + Morph (k=${k})`, withQuiet);
                  }
                }
              }

              // Try without morphology - just standard corners
              const justStandardCorners = mergeDotsWithStandardCorners(
                convertToStandardColors(flattenTransparency(baseImageData)),
                preprocessed.detectedPatterns
              );
              const withQuietNoMorph = addQuietZone(justStandardCorners, 40);
              decoded = tryDecode(withQuietNoMorph, "preprocessed-standard-corners-only");
              if (decoded) {
                addLog("✓ Decoded with standard corners replacement only!");
                return createResult(decoded, adjustedScaleX, adjustedScaleY, offsetX, offsetY,
                  "Standard corners replacement", withQuietNoMorph);
              }

              addLog("  - Preprocessing pipeline did not decode, trying other strategies...");
            } else {
              addLog(`  - Preprocessing found ${preprocessed?.detectedPatterns.length || 0} corner eyes (need 3)`);
            }
          } catch (e) {
            console.error("Preprocessing error:", e);
            addLog("  - Preprocessing error, continuing with other strategies...");
          }
        }
      }

      // ============ STRATEGY T: Transparent QR detection ============
      // This handles QRs with transparent backgrounds or no quiet zone
      addLog("Strategy T: Transparent/borderless QR detection...");
      await yieldToUI();
      {
        const baseImageData = extractRegion(imgElement, 0, 0, naturalWidth, naturalHeight,
          Math.min(naturalWidth, 1500), Math.min(naturalHeight, 1500));

        if (baseImageData) {
          const isTransparent = hasTransparency(baseImageData);
          addLog(`  - Image has transparency: ${isTransparent}`);

          // Always try these fixes - they help even non-transparent QRs
          const flattened = flattenTransparency(baseImageData);

          // Try with different padding sizes for quiet zone
          for (const padding of [40, 60, 80, 20]) {
            if (abortRef.current) return null;

            const padded = addQuietZone(flattened, padding);
            const paddedScaleX = naturalWidth / (padded.width - padding * 2);
            const paddedScaleY = naturalHeight / (padded.height - padding * 2);
            const paddedOffsetX = -padding * paddedScaleX;
            const paddedOffsetY = -padding * paddedScaleY;

            // Try direct decode on padded image
            let decoded = tryDecode(padded, `transparent-padded-${padding}`);
            if (decoded) return createResult(decoded, paddedScaleX, paddedScaleY, paddedOffsetX, paddedOffsetY, `Transparent QR (padding ${padding})`, padded);

            // Try with morphology using user kernel
            if (cvReady) {
              const morphed = applyMorphology(padded, kernelSize, "ellipse");
              if (morphed) {
                decoded = tryDecode(morphed, `transparent-morph-${padding}-k${kernelSize}`);
                if (decoded) return createResult(decoded, paddedScaleX, paddedScaleY, paddedOffsetX, paddedOffsetY, `Transparent + Morph (Kernel ${kernelSize})`, morphed);
              }
            }

            // Try inverted (white QR on dark/transparent background)
            const invertedData = new Uint8ClampedArray(padded.data);
            for (let i = 0; i < invertedData.length; i += 4) {
              invertedData[i] = 255 - invertedData[i];
              invertedData[i + 1] = 255 - invertedData[i + 1];
              invertedData[i + 2] = 255 - invertedData[i + 2];
            }
            const inverted = new ImageData(invertedData, padded.width, padded.height);
            decoded = tryDecode(inverted, `transparent-inverted-${padding}`);
            if (decoded) return createResult(decoded, paddedScaleX, paddedScaleY, paddedOffsetX, paddedOffsetY, `Inverted transparent QR`, inverted);
          }

          // Try at different scales with transparency fix
          for (const scale of [1, 1.5, 2, 0.75]) {
            if (abortRef.current) return null;

            const width = Math.floor(naturalWidth * scale);
            const height = Math.floor(naturalHeight * scale);
            if (width * height > 4000000) continue;

            const scaledData = extractRegion(imgElement, 0, 0, naturalWidth, naturalHeight, width, height);
            if (!scaledData) continue;

            const flattenedScaled = flattenTransparency(scaledData);
            const paddedScaled = addQuietZone(flattenedScaled, 50);

            const scaleX = naturalWidth / width;
            const scaleY = naturalHeight / height;
            const offsetX = -50 * scaleX;
            const offsetY = -50 * scaleY;

            let decoded = tryDecode(paddedScaled, `transparent-scaled-${scale}x`);
            if (decoded) return createResult(decoded, scaleX, scaleY, offsetX, offsetY, `Transparent (${scale}x)`, paddedScaled);

            // Morphology on scaled transparent image
            if (cvReady) {
              const morphed = applyMorphology(paddedScaled, kernelSize, "ellipse");
              if (morphed) {
                decoded = tryDecode(morphed, `transparent-scaled-morph-${scale}x`);
                if (decoded) return createResult(decoded, scaleX, scaleY, offsetX, offsetY, `Transparent + Morph (${scale}x)`, morphed);
              }
            }
          }
        }
      }

      // ============ STRATEGY C: Corner/Edge QR detection ============
      // QR codes are often placed in corners or edges of images
      addLog("Strategy C: Corner and edge region scan...");
      await yieldToUI();
      {
        // Define corner and edge regions as [x%, y%, width%, height%]
        const regions = [
          // Corners (25% of each dimension)
          { name: "top-right", x: 0.7, y: 0, w: 0.3, h: 0.35 },
          { name: "top-left", x: 0, y: 0, w: 0.35, h: 0.35 },
          { name: "bottom-right", x: 0.65, y: 0.65, w: 0.35, h: 0.35 },
          { name: "bottom-left", x: 0, y: 0.65, w: 0.35, h: 0.35 },
          // Top center (for QRs placed above subjects)
          { name: "top-center", x: 0.25, y: 0, w: 0.5, h: 0.35 },
          { name: "top-center-wide", x: 0.15, y: 0, w: 0.7, h: 0.4 },
          // Edges (full width/height, 30% deep)
          { name: "top-edge", x: 0.2, y: 0, w: 0.6, h: 0.3 },
          { name: "right-edge", x: 0.7, y: 0.2, w: 0.3, h: 0.6 },
          { name: "bottom-edge", x: 0.2, y: 0.7, w: 0.6, h: 0.3 },
          { name: "left-edge", x: 0, y: 0.2, w: 0.3, h: 0.6 },
          // Center region
          { name: "center", x: 0.25, y: 0.25, w: 0.5, h: 0.5 },
        ];

        for (const region of regions) {
          if (abortRef.current) return null;

          const rx = Math.floor(naturalWidth * region.x);
          const ry = Math.floor(naturalHeight * region.y);
          const rw = Math.floor(naturalWidth * region.w);
          const rh = Math.floor(naturalHeight * region.h);

          // Try at multiple upscale factors
          for (const upscale of [2, 2.5, 3, 1.5]) {
            const targetWidth = Math.floor(rw * upscale);
            const targetHeight = Math.floor(rh * upscale);

            if (targetWidth * targetHeight > 3000000) continue;
            if (targetWidth < 100 || targetHeight < 100) continue;

            let regionData = extractRegion(imgElement, rx, ry, rw, rh, targetWidth, targetHeight);
            if (!regionData) continue;

            // Flatten transparency and add quiet zone
            regionData = flattenTransparency(regionData);
            const paddedRegion = addQuietZone(regionData, 40);

            const scaleX = rw / targetWidth;
            const scaleY = rh / targetHeight;

            // Try direct decode
            let decoded = tryDecode(paddedRegion, `corner-${region.name}-${upscale}x`);
            if (decoded) return createResult(decoded, scaleX, scaleY, rx, ry, `Corner QR (${region.name})`, paddedRegion);

            // Try with morphology
            if (cvReady) {
              const morphed = applyMorphology(paddedRegion, kernelSize, "ellipse");
              if (morphed) {
                decoded = tryDecode(morphed, `corner-morph-${region.name}-k${kernelSize}`);
                if (decoded) return createResult(decoded, scaleX, scaleY, rx, ry, `Corner QR + Morph (${region.name})`, morphed);
              }
            }

            // Try inverted (for light QR on complex background)
            const invertedData = new Uint8ClampedArray(paddedRegion.data);
            for (let i = 0; i < invertedData.length; i += 4) {
              invertedData[i] = 255 - invertedData[i];
              invertedData[i + 1] = 255 - invertedData[i + 1];
              invertedData[i + 2] = 255 - invertedData[i + 2];
            }
            const inverted = new ImageData(invertedData, paddedRegion.width, paddedRegion.height);
            decoded = tryDecode(inverted, `corner-inverted-${region.name}`);
            if (decoded) return createResult(decoded, scaleX, scaleY, rx, ry, `Inverted corner (${region.name})`, inverted);

            // Try adaptive threshold on region
            if (cvReady) {
              const adaptive = applyAdaptiveThreshold(paddedRegion, 21, 5);
              if (adaptive) {
                decoded = tryDecode(adaptive, `corner-adaptive-${region.name}`);
                if (decoded) return createResult(decoded, scaleX, scaleY, rx, ry, `Corner adaptive (${region.name})`, adaptive);
              }

              // Try multiple adaptive threshold settings for semi-transparent QRs
              const adaptiveConfigs = [
                { block: 11, c: 2 },
                { block: 15, c: 3 },
                { block: 31, c: 5 },
                { block: 41, c: 8 },
                { block: 51, c: 10 },
              ];

              for (const cfg of adaptiveConfigs) {
                const adaptiveResult = applyAdaptiveThreshold(paddedRegion, cfg.block, cfg.c);
                if (adaptiveResult) {
                  decoded = tryDecode(adaptiveResult, `corner-adaptive-${region.name}-b${cfg.block}`);
                  if (decoded) return createResult(decoded, scaleX, scaleY, rx, ry, `Corner adaptive b${cfg.block} (${region.name})`, adaptiveResult);
                }
              }

              // Try Otsu thresholding for semi-transparent overlaid QRs
              const otsu = applyOtsuThreshold(paddedRegion);
              if (otsu) {
                decoded = tryDecode(otsu, `corner-otsu-${region.name}`);
                if (decoded) return createResult(decoded, scaleX, scaleY, rx, ry, `Corner Otsu (${region.name})`, otsu);
              }

              // Try sharpening + adaptive for faded/blended QRs
              const sharpened = sharpenImage(paddedRegion);
              if (sharpened) {
                decoded = tryDecode(sharpened, `corner-sharp-${region.name}`);
                if (decoded) return createResult(decoded, scaleX, scaleY, rx, ry, `Corner sharp (${region.name})`, sharpened);

                const sharpAdaptive = applyAdaptiveThreshold(sharpened, 21, 5);
                if (sharpAdaptive) {
                  decoded = tryDecode(sharpAdaptive, `corner-sharp-adaptive-${region.name}`);
                  if (decoded) return createResult(decoded, scaleX, scaleY, rx, ry, `Corner sharp+adaptive (${region.name})`, sharpAdaptive);
                }
              }

              // Try high-pass sharpening for very faded QRs
              const highPass = applyHighPassSharpening(paddedRegion, 2.0);
              if (highPass) {
                decoded = tryDecode(highPass, `corner-highpass-${region.name}`);
                if (decoded) return createResult(decoded, scaleX, scaleY, rx, ry, `Corner high-pass (${region.name})`, highPass);
              }
            }
          }
        }
      }

      // ============ STRATEGY D: Dot-style QR codes ============
      // These QRs use circular dots instead of squares - need aggressive morphology
      addLog("Strategy D: Dot-style QR detection...");
      await yieldToUI();
      if (cvReady) {
        // Try at multiple scales
        for (const scale of [1, 0.75, 0.5, 1.5]) {
          if (abortRef.current) return null;

          const width = Math.floor(naturalWidth * scale);
          const height = Math.floor(naturalHeight * scale);
          if (width * height > 4000000 || width < 200 || height < 200) continue;

          let imageData = extractRegion(imgElement, 0, 0, naturalWidth, naturalHeight, width, height);
          if (!imageData) continue;

          imageData = flattenTransparency(imageData);
          const paddedData = addQuietZone(imageData, 50);

          const scaleX = naturalWidth / width;
          const scaleY = naturalHeight / height;

          // Different dilation + closing combinations for dot patterns
          const dotConfigs = [
            { dilate: 5, close: 9 },
            { dilate: 7, close: 11 },
            { dilate: 9, close: 13 },
            { dilate: 11, close: 15 },
            { dilate: 13, close: 17 },
            { dilate: 7, close: 15 },
            { dilate: 9, close: 17 },
            { dilate: 5, close: 13 },
            { dilate: 15, close: 21 },
            { dilate: 17, close: 23 },
          ];

          for (const config of dotConfigs) {
            if (abortRef.current) return null;

            const dotMorphed = applyDotStyleMorphology(paddedData, config.dilate, config.close);
            if (dotMorphed) {
              const decoded = tryDecode(dotMorphed, `dot-style-d${config.dilate}-c${config.close}-${scale}x`);
              if (decoded) return createResult(decoded, scaleX, scaleY, -50 * scaleX, -50 * scaleY, `Dot QR (d${config.dilate}/c${config.close})`, dotMorphed);
            }
          }

          // Try open-close combinations
          const openCloseConfigs = [
            { open: 3, close: 9 },
            { open: 5, close: 11 },
            { open: 3, close: 13 },
            { open: 5, close: 15 },
            { open: 7, close: 17 },
          ];

          for (const config of openCloseConfigs) {
            if (abortRef.current) return null;

            const openClosed = applyOpenClose(paddedData, config.open, config.close);
            if (openClosed) {
              const decoded = tryDecode(openClosed, `open-close-o${config.open}-c${config.close}-${scale}x`);
              if (decoded) return createResult(decoded, scaleX, scaleY, -50 * scaleX, -50 * scaleY, `Dot QR open-close (o${config.open}/c${config.close})`, openClosed);
            }
          }

          // Try very large kernels for heavily dotted patterns
          const largeKernels = [21, 25, 29, 33, 37, 41];
          for (const k of largeKernels) {
            if (abortRef.current) return null;

            const largeMorphed = applyMorphology(paddedData, k, "ellipse");
            if (largeMorphed) {
              const decoded = tryDecode(largeMorphed, `dot-large-k${k}-${scale}x`);
              if (decoded) return createResult(decoded, scaleX, scaleY, -50 * scaleX, -50 * scaleY, `Dot QR (kernel ${k})`, largeMorphed);
            }
          }
        }
      }

      // ============ STRATEGY 0: User-selected kernel size ============
      addLog(`Strategy 0: User-selected kernel (${kernelSize}×${kernelSize})...`);
      await yieldToUI();
      if (cvReady && kernelSize > 3) {
        for (const scale of [1, 0.75, 1.25, 1.5]) {
          if (abortRef.current) return null;

          const width = Math.floor(naturalWidth * scale);
          const height = Math.floor(naturalHeight * scale);
          if (width * height > 4000000) continue;

          let imageData = extractRegion(imgElement, 0, 0, naturalWidth, naturalHeight, width, height);
          if (!imageData) continue;

          // Apply transparency fix
          imageData = flattenTransparency(imageData);

          const scaleX = naturalWidth / width;
          const scaleY = naturalHeight / height;

          // Try user-selected kernel with ellipse shape
          const morphedEllipse = applyMorphology(imageData, kernelSize, "ellipse");
          if (morphedEllipse) {
            const decoded = tryDecode(morphedEllipse, `user-kernel-ellipse-${scale}x-k${kernelSize}`);
            if (decoded) return createResult(decoded, scaleX, scaleY, 0, 0, `Morphology (Kernel ${kernelSize})`, morphedEllipse);
          }

          // Try user-selected kernel with rect shape
          const morphedRect = applyMorphology(imageData, kernelSize, "rect");
          if (morphedRect) {
            const decoded = tryDecode(morphedRect, `user-kernel-rect-${scale}x-k${kernelSize}`);
            if (decoded) return createResult(decoded, scaleX, scaleY, 0, 0, `Morphology rect (Kernel ${kernelSize})`, morphedRect);
          }
        }
      }

      // ============ STRATEGY 1: Raw image at multiple scales ============
      addLog("Strategy 1: Raw image scan...");
      await yieldToUI();
      const scales = [1, 0.75, 0.5, 1.25, 1.5, 2];

      for (const scale of scales) {
        if (abortRef.current) return null;

        const width = Math.floor(naturalWidth * scale);
        const height = Math.floor(naturalHeight * scale);
        if (width * height > 4000000) continue;

        let imageData = extractRegion(imgElement, 0, 0, naturalWidth, naturalHeight, width, height);
        if (!imageData) continue;

        // Apply transparency fix
        imageData = flattenTransparency(imageData);

        const scaleX = naturalWidth / width;
        const scaleY = naturalHeight / height;

        // Try raw decode first
        const decoded = tryDecode(imageData, `raw-${scale}x`);
        if (decoded) return createResult(decoded, scaleX, scaleY, 0, 0, `Raw image (${scale}x)`, imageData);
      }

      // ============ STRATEGY 2: Stylized QR using USER-SELECTED kernel ============
      // Uses ONLY the kernel size selected by the user
      addLog(`Strategy 2: Stylized QR with user kernel (${kernelSize}×${kernelSize})...`);
      await yieldToUI();
      if (cvReady) {
        // Process at multiple scales for stylized QRs
        for (const scale of [1, 0.75, 1.25, 0.5, 1.5, 2]) {
          if (abortRef.current) return null;

          const width = Math.floor(naturalWidth * scale);
          const height = Math.floor(naturalHeight * scale);
          if (width * height > 4000000) continue;

          const imageData = extractRegion(imgElement, 0, 0, naturalWidth, naturalHeight, width, height);
          if (!imageData) continue;

          const scaleX = naturalWidth / width;
          const scaleY = naturalHeight / height;

          // Use ONLY the user-selected kernel size
          // Ellipse kernel - best for circular and rounded shapes
          const morphedEllipse = applyMorphology(imageData, kernelSize, "ellipse");
          if (morphedEllipse) {
            const decoded = tryDecode(morphedEllipse, `morph-ellipse-${scale}x-k${kernelSize}`);
            if (decoded) return createResult(decoded, scaleX, scaleY, 0, 0, `Morphology (Kernel ${kernelSize})`, morphedEllipse);
          }

          // Rectangle kernel - for cross/plus shaped dots
          const morphedRect = applyMorphology(imageData, kernelSize, "rect");
          if (morphedRect) {
            const decoded = tryDecode(morphedRect, `morph-rect-${scale}x-k${kernelSize}`);
            if (decoded) return createResult(decoded, scaleX, scaleY, 0, 0, `Morphology rect (Kernel ${kernelSize})`, morphedRect);
          }
        }
      }

      // ============ STRATEGY 3: Adaptive threshold ============
      addLog("Strategy 3: Adaptive threshold...");
      await yieldToUI();
      if (cvReady) {
        for (const scale of [1, 0.75, 1.5]) {
          const width = Math.floor(naturalWidth * scale);
          const height = Math.floor(naturalHeight * scale);
          if (width * height > 3000000) continue;

          const imageData = extractRegion(imgElement, 0, 0, naturalWidth, naturalHeight, width, height);
          if (!imageData) continue;

          const scaleX = naturalWidth / width;
          const scaleY = naturalHeight / height;

          for (const blockSize of [11, 15, 21, 31]) {
            const adaptive = applyAdaptiveThreshold(imageData, blockSize, 2);
            if (adaptive) {
              const decoded = tryDecode(adaptive, `adaptive-${scale}x-b${blockSize}`);
              if (decoded) return createResult(decoded, scaleX, scaleY, 0, 0, `Adaptive threshold (block ${blockSize})`, adaptive);
            }
          }
        }
      }

      // ============ STRATEGY 4: Sharpening for blurred QRs ============
      addLog("Strategy 4: Sharpening and deblurring...");
      await yieldToUI();
      if (cvReady) {
        for (const scale of [1, 1.5, 2]) {
          const width = Math.floor(naturalWidth * scale);
          const height = Math.floor(naturalHeight * scale);
          if (width * height > 3000000) continue;

          const imageData = extractRegion(imgElement, 0, 0, naturalWidth, naturalHeight, width, height);
          if (!imageData) continue;

          const scaleX = naturalWidth / width;
          const scaleY = naturalHeight / height;

          // Basic sharpening
          const sharpened = sharpenImage(imageData);
          if (sharpened) {
            let decoded = tryDecode(sharpened, `sharpened-${scale}x`);
            if (decoded) return createResult(decoded, scaleX, scaleY, 0, 0, `Sharpened (${scale}x)`, sharpened);

            // Sharpened + morphology using USER-SELECTED kernel
            const morphed = applyMorphology(sharpened, kernelSize, "ellipse");
            if (morphed) {
              decoded = tryDecode(morphed, `sharp-morph-${scale}x-k${kernelSize}`);
              if (decoded) return createResult(decoded, scaleX, scaleY, 0, 0, `Sharpened + morph (Kernel ${kernelSize})`, morphed);
            }
          }

          // Unsharp mask sharpening (stronger)
          for (const strength of [1.5, 2.5]) {
            const unsharp = applyUnsharpMask(imageData, strength, 1.0);
            if (unsharp) {
              const decoded = tryDecode(unsharp, `unsharp-${scale}x-s${strength}`);
              if (decoded) return createResult(decoded, scaleX, scaleY, 0, 0, `Unsharp mask (strength ${strength})`, unsharp);
            }
          }

          // Laplacian sharpening
          const laplacian = applyLaplacianSharpening(imageData, 0.7);
          if (laplacian) {
            const decoded = tryDecode(laplacian, `laplacian-${scale}x`);
            if (decoded) return createResult(decoded, scaleX, scaleY, 0, 0, `Laplacian sharpening (${scale}x)`, laplacian);
          }

          // High-pass sharpening
          const highpass = applyHighPassSharpening(imageData, 1.0);
          if (highpass) {
            const decoded = tryDecode(highpass, `highpass-${scale}x`);
            if (decoded) return createResult(decoded, scaleX, scaleY, 0, 0, `High-pass sharpening (${scale}x)`, highpass);
          }

          // Otsu threshold
          const otsu = applyOtsuThreshold(imageData);
          if (otsu) {
            const decoded = tryDecode(otsu, `otsu-${scale}x`);
            if (decoded) return createResult(decoded, scaleX, scaleY, 0, 0, `Otsu threshold (${scale}x)`, otsu);
          }
        }
      }

      // ============ STRATEGY 5: Sliding window for small QRs ============
      addLog("Strategy 5: Sliding window...");
      await yieldToUI();
      const windowRatios = [0.5, 0.4, 0.3];
      const gridSteps = 3;

      for (const windowRatio of windowRatios) {
        if (abortRef.current) return null;

        const windowWidth = Math.floor(naturalWidth * windowRatio);
        const windowHeight = Math.floor(naturalHeight * windowRatio);
        const stepX = Math.floor((naturalWidth - windowWidth) / (gridSteps - 1));
        const stepY = Math.floor((naturalHeight - windowHeight) / (gridSteps - 1));

        for (let gy = 0; gy < gridSteps; gy++) {
          for (let gx = 0; gx < gridSteps; gx++) {
            if (abortRef.current) return null;

            const sx = Math.min(gx * stepX, naturalWidth - windowWidth);
            const sy = Math.min(gy * stepY, naturalHeight - windowHeight);

            const targetScale = windowRatio < 0.4 ? 2.5 : 2;
            const targetWidth = Math.floor(windowWidth * targetScale);
            const targetHeight = Math.floor(windowHeight * targetScale);

            if (targetWidth * targetHeight > 2000000) continue;

            const imageData = extractRegion(imgElement, sx, sy, windowWidth, windowHeight, targetWidth, targetHeight);
            if (!imageData) continue;

            const scaleX = windowWidth / targetWidth;
            const scaleY = windowHeight / targetHeight;

            // Try raw
            let decoded = tryDecode(imageData, `window-${windowRatio}-[${gx},${gy}]`);
            if (decoded) return createResult(decoded, scaleX, scaleY, sx, sy, `Window ${Math.round(windowRatio * 100)}% [${gx},${gy}]`, imageData);

            // Try morphology using USER-SELECTED kernel
            if (cvReady) {
              const morphed = applyMorphology(imageData, kernelSize, "ellipse");
              if (morphed) {
                decoded = tryDecode(morphed, `window-morph-${windowRatio}-k${kernelSize}`);
                if (decoded) return createResult(decoded, scaleX, scaleY, sx, sy, `Window morph (Kernel ${kernelSize})`, morphed);
              }
            }
          }
        }
      }

      // ============ STRATEGY 6: Final attempt with user kernel at different resolutions ============
      addLog(`Strategy 6: Final attempt with user kernel (${kernelSize}×${kernelSize})...`);
      await yieldToUI();
      if (cvReady) {
        // Try at different resolutions
        for (const maxDim of [1200, 800, 600, 400]) {
          const imageData = extractRegion(imgElement, 0, 0, naturalWidth, naturalHeight,
            Math.min(naturalWidth, maxDim), Math.min(naturalHeight, maxDim));

          if (imageData) {
            const scaleX = naturalWidth / imageData.width;
            const scaleY = naturalHeight / imageData.height;

            // Use user-selected kernel
            const morphed = applyMorphology(imageData, kernelSize, "ellipse");
            if (morphed) {
              const decoded = tryDecode(morphed, `final-morph-${maxDim}-k${kernelSize}`);
              if (decoded) return createResult(decoded, scaleX, scaleY, 0, 0, `Morphology (Kernel ${kernelSize})`, morphed);
            }
          }
        }
      }

      addLog("✗ Detection failed - no QR code found");
      await yieldToUI();
      return null;
    },
    [cvReady, addLog, extractRegion, tryDecode, applyMorphology, applyDotStyleMorphology, applyOpenClose, applyAdaptiveThreshold, applyOtsuThreshold, applyUnsharpMask, applyLaplacianSharpening, applyHighPassSharpening, sharpenImage, cropQRCode, imageDataToUrl, kernelSize, flattenTransparency, addQuietZone, hasTransparency, preprocessQRImage, extractCornerEyes, applyMorphologyToDots, mergeDotsWithStandardCorners, convertToStandardColors]
  );

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const selectedFile = e.target.files?.[0];
    if (selectedFile) {
      abortRef.current = true;
      setFile(selectedFile);
      setResult(null);
      setErrorMessage(null);
      setProcessingStep("idle");
      setProcessingLog([]);
      setProcessedImageUrl(null);
      setManualMorphPreview(null);
      setCurrentStrategy("");
      setStrategiesCompleted([]);
      setCornerEyesPreview(null);
      setQrWithEyesPreview(null);
      setDetectedFinderPatterns([]);
      setPreprocessingPreviews([]);
      setDotsOnlyPreview(null);
      setStandardCornersPreview(null);
      setMergedPreview(null);
    }
  };

  // Track if we're in reprocess mode to avoid duplicate detection
  const isReprocessingRef = useRef(false);

  const handleImageLoad = useCallback(async () => {
    // Skip if we're reprocessing (reprocessImage handles detection directly)
    if (isReprocessingRef.current) {
      isReprocessingRef.current = false;
      return;
    }

    const hiddenImage = document.getElementById("imageToDecode") as HTMLImageElement;
    if (hiddenImage && !result && processingStep === "idle") {
      try {
        setProcessingStep("loading-image");
        await new Promise((r) => setTimeout(r, 50));

        setProcessingStep("detecting-qr");

        // Detect and extract corner eyes
        const canvas = document.createElement("canvas");
        canvas.width = hiddenImage.naturalWidth;
        canvas.height = hiddenImage.naturalHeight;
        const ctx = canvas.getContext("2d");
        if (ctx) {
          ctx.drawImage(hiddenImage, 0, 0);
          const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
          const patterns = detectFinderPatterns(imageData);
          setDetectedFinderPatterns(patterns);
          if (patterns.length > 0) {
            const { qrWithEyes, individualEyes } = extractCornerEyes(imageData, patterns);
            setQrWithEyesPreview(qrWithEyes);
            setCornerEyesPreview(individualEyes);
            addLog(`👁️ Detected ${patterns.length} corner eye(s)`);
          }
        }

        const qrResult = await detectAndCropQR(hiddenImage);

        if (qrResult) {
          setProcessingStep("cropping-qr");
          await new Promise((r) => setTimeout(r, 50));
          setResult(qrResult);
          setProcessingStep("complete");
        } else {
          setErrorMessage("Unable to find QR code. Try adjusting kernel size and reprocess.");
          setProcessingStep("error");
        }
      } catch (error) {
        console.error("Detection error:", error);
        setErrorMessage("An error occurred during detection");
        setProcessingStep("error");
      }

      URL.revokeObjectURL(hiddenImage.src);
    }
  }, [result, processingStep, detectAndCropQR, detectFinderPatterns, extractCornerEyes, addLog]);

  const reprocessImage = useCallback(async () => {
    abortRef.current = true;
    setResult(null);
    setErrorMessage(null);
    setProcessingStep("idle");
    setProcessingLog([]);
    setProcessedImageUrl(null);
    setCurrentStrategy("");
    setStrategiesCompleted([]);
    setPreprocessingPreviews([]);
    setDotsOnlyPreview(null);
    setStandardCornersPreview(null);
    setMergedPreview(null);
    setCornerEyesPreview(null);
    setQrWithEyesPreview(null);
    setDetectedFinderPatterns([]);

    // Wait a moment for state to settle
    await new Promise(r => setTimeout(r, 100));
    abortRef.current = false;

    const hiddenImage = document.getElementById("imageToDecode") as HTMLImageElement;
    if (hiddenImage && file) {
      // Mark that we're reprocessing so handleImageLoad doesn't run
      isReprocessingRef.current = true;

      // Reload the image
      hiddenImage.src = URL.createObjectURL(file);

      // Wait for image to load
      await new Promise<void>((resolve) => {
        if (hiddenImage.complete && hiddenImage.naturalWidth) {
          resolve();
        } else {
          const onLoadHandler = () => {
            hiddenImage.removeEventListener('load', onLoadHandler);
            resolve();
          };
          hiddenImage.addEventListener('load', onLoadHandler);
        }
      });

      // Now run detection directly with current kernelSize
      try {
        setProcessingStep("detecting-qr");
        console.log(`Reprocessing with kernel size: ${kernelSize}`);

        const qrResult = await detectAndCropQR(hiddenImage);

        if (qrResult) {
          setProcessingStep("cropping-qr");
          await new Promise((r) => setTimeout(r, 50));
          setResult(qrResult);
          setProcessingStep("complete");
        } else {
          setErrorMessage("Unable to find QR code. Try adjusting kernel size and reprocess.");
          setProcessingStep("error");
        }
      } catch (error) {
        console.error("Detection error:", error);
        setErrorMessage("An error occurred during detection");
        setProcessingStep("error");
      }

      URL.revokeObjectURL(hiddenImage.src);
    }
  }, [file, kernelSize, detectAndCropQR]);

  // Generate morphology preview when kernel size changes
  const generateMorphPreview = useCallback((kSize: number) => {
    if (!cvReady || !file) return;

    const hiddenImage = document.getElementById("imageToDecode") as HTMLImageElement;
    if (!hiddenImage || !hiddenImage.naturalWidth) return;

    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    // Scale down for preview performance
    const maxSize = 600;
    const scale = Math.min(1, maxSize / Math.max(hiddenImage.naturalWidth, hiddenImage.naturalHeight));
    canvas.width = Math.floor(hiddenImage.naturalWidth * scale);
    canvas.height = Math.floor(hiddenImage.naturalHeight * scale);

    ctx.drawImage(hiddenImage, 0, 0, canvas.width, canvas.height);
    const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);

    // Apply morphology with the selected kernel
    const morphed = applyMorphology(imageData, kSize, "ellipse");
    if (morphed) {
      setManualMorphPreview(imageDataToUrl(morphed));
    }
  }, [cvReady, file, applyMorphology, imageDataToUrl]);

  // Update preview when kernel size changes
  const handleKernelChange = useCallback((newKernelSize: number) => {
    setKernelSize(newKernelSize);
    generateMorphPreview(newKernelSize);
  }, [generateMorphPreview]);

  const getProcessingMessage = () => {
    switch (processingStep) {
      case "loading-image": return "Loading image...";
      case "detecting-qr": return "Detecting QR code (trying multiple strategies)...";
      case "cropping-qr": return "Extracting QR code...";
      default: return "";
    }
  };

  const isProcessing = ["loading-image", "detecting-qr", "cropping-qr"].includes(processingStep);

  return (
    <main className="min-h-screen w-full bg-slate-900 p-8">
      <div className="max-w-6xl mx-auto">
        <h1 className="text-3xl font-bold text-white mb-8 text-center">
          QR Code Detector & Extractor
        </h1>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
          {/* Left Panel */}
          <div className="space-y-6">
            {/* File Upload */}
            <div className="bg-slate-800/50 backdrop-blur-sm p-6 rounded-2xl border border-slate-700">
              <label className="block">
                <span className="text-slate-300 font-medium mb-2 block">Upload Image</span>
                <input
                  type="file"
                  accept="image/*"
                  onChange={handleFileChange}
                  disabled={isProcessing}
                  className="block w-full text-slate-300 file:mr-4 file:py-2 file:px-4 file:rounded-lg file:border-0 file:bg-blue-600 file:text-white hover:file:bg-blue-700 file:cursor-pointer disabled:opacity-50"
                />
              </label>
            </div>

            {/* Processing Indicator */}
            {isProcessing && (
              <div className="bg-gradient-to-br from-blue-900/40 to-indigo-900/30 backdrop-blur-sm p-6 rounded-2xl border border-blue-500/50 shadow-lg shadow-blue-500/10">
                <div className="flex items-center gap-4 mb-4">
                  <div className="relative">
                    <div className="w-12 h-12 border-4 border-blue-500/30 rounded-full"></div>
                    <div className="absolute top-0 left-0 w-12 h-12 border-4 border-transparent border-t-blue-400 border-r-blue-400 rounded-full animate-spin"></div>
                    <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 w-6 h-6 bg-blue-500/20 rounded-full animate-pulse"></div>
                  </div>
                  <div className="flex-1">
                    <p className="text-blue-200 font-bold text-lg">{getProcessingMessage()}</p>
                    <p className="text-blue-400/70 text-sm">Analyzing image for QR codes...</p>
                  </div>
                </div>

                {/* Current Strategy Banner */}
                {currentStrategy && (
                  <div className="mb-3 bg-blue-600/30 border border-blue-500/40 rounded-xl px-4 py-3">
                    <div className="flex items-center gap-2">
                      <div className="w-2 h-2 bg-blue-400 rounded-full animate-pulse"></div>
                      <span className="text-blue-100 font-semibold text-sm">Current:</span>
                      <span className="text-blue-200 font-mono text-sm">{currentStrategy}</span>
                    </div>
                  </div>
                )}

                {/* Strategies Progress */}
                {strategiesCompleted.length > 0 && (
                  <div className="mb-3 flex flex-wrap gap-2">
                    {strategiesCompleted.map((strategy, i) => (
                      <span
                        key={i}
                        className={`px-2 py-1 rounded-md text-xs font-mono ${i === strategiesCompleted.length - 1
                          ? 'bg-blue-500/40 text-blue-200 border border-blue-400/50'
                          : 'bg-slate-700/50 text-slate-400'
                          }`}
                      >
                        {strategy}
                      </span>
                    ))}
                  </div>
                )}

                {/* Processing Log - Detailed View */}
                <div className="bg-slate-900/70 rounded-xl border border-slate-700/50 overflow-hidden">
                  <div className="px-3 py-2 bg-slate-800/50 border-b border-slate-700/50 flex items-center justify-between">
                    <span className="text-slate-400 text-xs font-medium">Processing Log</span>
                    <span className="text-slate-500 text-xs">{processingLog.length} entries</span>
                  </div>
                  <div
                    ref={logContainerRef}
                    className="p-3 max-h-48 overflow-y-auto space-y-1 scrollbar-thin scrollbar-thumb-slate-700 scrollbar-track-transparent"
                  >
                    {processingLog.length === 0 ? (
                      <p className="text-slate-500 text-xs font-mono italic">Starting detection...</p>
                    ) : (
                      processingLog.map((log, i) => (
                        <p
                          key={i}
                          className={`text-xs font-mono leading-relaxed ${log.startsWith("✓")
                            ? "text-emerald-400 font-semibold"
                            : log.startsWith("✗")
                              ? "text-red-400"
                              : log.startsWith("⚠")
                                ? "text-amber-400"
                                : log.startsWith("Strategy ")
                                  ? "text-blue-300 font-medium mt-2 pt-2 border-t border-slate-700/50"
                                  : "text-slate-400"
                            }`}
                        >
                          {log}
                        </p>
                      ))
                    )}
                  </div>
                </div>
              </div>
            )}

            {/* Original Image Preview */}
            {file && !isProcessing && (
              <div className="bg-slate-800/50 backdrop-blur-sm p-6 rounded-2xl border border-slate-700">
                <p className="text-slate-300 font-medium mb-3">Original Image</p>
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={URL.createObjectURL(file)}
                  alt="Original"
                  className="max-w-full max-h-80 object-contain rounded-lg mx-auto"
                />
              </div>
            )}

            {/* Morphology Controls */}
            {file && (
              <div className="bg-slate-800/50 backdrop-blur-sm p-6 rounded-2xl border border-slate-700">
                <p className="text-slate-300 font-medium mb-4">Processing Settings</p>
                <div className="space-y-3">
                  <div className="flex justify-between text-sm">
                    <span className="text-slate-400">Manual Kernel Size</span>
                    <span className="text-blue-400 font-mono">{kernelSize}×{kernelSize}</span>
                  </div>
                  <input
                    type="range"
                    min="3"
                    max="51"
                    step="1"
                    value={kernelSize}
                    onChange={(e) => handleKernelChange(parseInt(e.target.value))}
                    disabled={isProcessing || !cvReady}
                    className="w-full h-2 bg-slate-700 rounded-lg appearance-none cursor-pointer accent-blue-500 disabled:opacity-50"
                  />
                  <p className="text-slate-500 text-xs">
                    For stylized QR codes with dots, try higher values (15-40). Drag to preview morphology effect.
                  </p>
                </div>

                {/* Manual Morphology Preview */}
                {manualMorphPreview && cvReady && (
                  <div className="mt-4">
                    <p className="text-slate-400 text-sm mb-2">Morphology Preview (Kernel: {kernelSize}×{kernelSize})</p>
                    <div className="bg-slate-900 p-3 rounded-xl border border-slate-600 max-h-48 overflow-hidden">
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img
                        src={manualMorphPreview}
                        alt={`Morphology preview with kernel ${kernelSize}`}
                        className="max-w-full max-h-40 object-contain mx-auto"
                      />
                    </div>
                    <p className="text-slate-500 text-xs mt-2">
                      This shows how morphology connects/fills the QR dots
                    </p>
                  </div>
                )}

                <button
                  onClick={reprocessImage}
                  disabled={isProcessing}
                  className="mt-4 w-full py-2.5 bg-blue-600 hover:bg-blue-700 disabled:bg-slate-600 text-white font-semibold rounded-xl transition-colors"
                >
                  {isProcessing ? "Processing..." : "Reprocess Image"}
                </button>
              </div>
            )}

            {/* Hidden image */}
            {file && (
              // eslint-disable-next-line @next/next/no-img-element
              <img
                id="imageToDecode"
                onLoad={handleImageLoad}
                alt="processing"
                src={URL.createObjectURL(file)}
                className="hidden"
              />
            )}
          </div>

          {/* Right Panel */}
          <div className="space-y-6">
            {/* Error */}
            {processingStep === "error" && errorMessage && (
              <div className="bg-red-900/30 backdrop-blur-sm p-6 rounded-2xl border border-red-500/50">
                <div className="flex items-center gap-3">
                  <div className="w-10 h-10 rounded-full bg-red-500/20 flex items-center justify-center">
                    <svg className="w-5 h-5 text-red-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
                    </svg>
                  </div>
                  <div>
                    <p className="text-red-300 font-semibold">Detection Failed</p>
                    <p className="text-red-400/70 text-sm">{errorMessage}</p>
                  </div>
                </div>

                {/* Show log on error */}
                {processingLog.length > 0 && (
                  <div className="mt-4 bg-slate-900/50 rounded-lg p-3 max-h-48 overflow-y-auto">
                    <p className="text-slate-500 text-xs mb-2">Detection log:</p>
                    {processingLog.map((log, i) => (
                      <p key={i} className="text-slate-400 text-xs font-mono">{log}</p>
                    ))}
                  </div>
                )}
              </div>
            )}

            {/* Success */}
            {result && result.croppedImageUrl && (
              <div className="bg-emerald-900/30 backdrop-blur-sm p-6 rounded-2xl border border-emerald-500/50">
                <div className="flex items-center gap-3 mb-4">
                  <div className="w-10 h-10 rounded-full bg-emerald-500/20 flex items-center justify-center">
                    <svg className="w-5 h-5 text-emerald-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                      <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M5 13l4 4L19 7" />
                    </svg>
                  </div>
                  <div>
                    <p className="text-emerald-300 font-semibold">QR Code Found!</p>
                    <p className="text-emerald-400/70 text-sm">{result.strategy}</p>
                  </div>
                </div>

                {/* Cropped QR and Processed Image side by side */}
                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  {/* Cropped QR Code */}
                  <div>
                    <p className="text-slate-400 text-sm mb-2 text-center">Detected QR Code</p>
                    <div className="bg-white p-4 rounded-xl">
                      {/* eslint-disable-next-line @next/next/no-img-element */}
                      <img
                        src={result.croppedImageUrl}
                        alt="Cropped QR Code"
                        className="max-w-full max-h-48 object-contain mx-auto"
                      />
                    </div>
                  </div>

                  {/* Processed Image (Morphology Applied) */}
                  {processedImageUrl && (
                    <div>
                      <p className="text-slate-400 text-sm mb-2 text-center">Processed Image</p>
                      <div className="bg-slate-800 p-4 rounded-xl border border-slate-700">
                        {/* eslint-disable-next-line @next/next/no-img-element */}
                        <img
                          src={processedImageUrl}
                          alt="Processed Image with Morphology"
                          className="max-w-full max-h-48 object-contain mx-auto"
                        />
                      </div>
                    </div>
                  )}

                  {/* Corner Eyes Preview - Two Panels */}
                  {(qrWithEyesPreview || cornerEyesPreview) && (
                    <div className="col-span-2 space-y-4">
                      <p className="text-slate-300 text-sm font-medium text-center">
                        🎯 Corner Eyes Detection ({detectedFinderPatterns.length} found)
                      </p>

                      {/* Panel 1: QR with highlighted corner eye locations */}
                      {qrWithEyesPreview && (
                        <div>
                          <p className="text-slate-400 text-xs mb-2 text-center">
                            QR with Detected Eye Locations
                          </p>
                          <div className="bg-slate-800 p-4 rounded-xl border border-purple-500/50">
                            {/* eslint-disable-next-line @next/next/no-img-element */}
                            <img
                              src={qrWithEyesPreview}
                              alt="QR with detected corner eyes"
                              className="max-w-full max-h-64 object-contain mx-auto"
                            />
                          </div>
                        </div>
                      )}

                      {/* Panel 2: Individual extracted corner eyes */}
                      {cornerEyesPreview && (
                        <div>
                          <p className="text-slate-400 text-xs mb-2 text-center">
                            Extracted Corner Eyes (Individual)
                          </p>
                          <div className="bg-slate-800 p-4 rounded-xl border border-blue-500/50">
                            {/* eslint-disable-next-line @next/next/no-img-element */}
                            <img
                              src={cornerEyesPreview}
                              alt="Extracted corner eyes"
                              className="max-w-full max-h-40 object-contain mx-auto"
                            />
                          </div>
                        </div>
                      )}

                      {/* Panel 3: Preprocessing steps grid */}
                      {(dotsOnlyPreview || standardCornersPreview || mergedPreview) && (
                        <div className="mt-4">
                          <p className="text-slate-300 text-xs font-medium mb-3 text-center">
                            Preprocessing Pipeline Steps
                          </p>
                          <div className="grid grid-cols-3 gap-3">
                            {/* Dots Only */}
                            {dotsOnlyPreview && (
                              <div className="text-center">
                                <p className="text-slate-500 text-xs mb-1">Dots Only</p>
                                <div className="bg-slate-900 p-2 rounded-lg border border-orange-500/30">
                                  {/* eslint-disable-next-line @next/next/no-img-element */}
                                  <img
                                    src={dotsOnlyPreview}
                                    alt="QR with corner eyes removed"
                                    className="max-w-full max-h-28 object-contain mx-auto"
                                  />
                                </div>
                              </div>
                            )}

                            {/* Standard Corners */}
                            {standardCornersPreview && (
                              <div className="text-center">
                                <p className="text-slate-500 text-xs mb-1">Standard Corners</p>
                                <div className="bg-slate-900 p-2 rounded-lg border border-green-500/30">
                                  {/* eslint-disable-next-line @next/next/no-img-element */}
                                  <img
                                    src={standardCornersPreview}
                                    alt="Standard corner eye patterns"
                                    className="max-w-full max-h-28 object-contain mx-auto"
                                  />
                                </div>
                              </div>
                            )}

                            {/* Merged Result */}
                            {mergedPreview && (
                              <div className="text-center">
                                <p className="text-slate-500 text-xs mb-1">Merged Result</p>
                                <div className="bg-slate-900 p-2 rounded-lg border border-emerald-500/30">
                                  {/* eslint-disable-next-line @next/next/no-img-element */}
                                  <img
                                    src={mergedPreview}
                                    alt="Final merged QR"
                                    className="max-w-full max-h-28 object-contain mx-auto"
                                  />
                                </div>
                              </div>
                            )}
                          </div>
                        </div>
                      )}

                      {/* Full preprocessing pipeline preview */}
                      {preprocessingPreviews.length > 0 && (
                        <div className="mt-4">
                          <details className="group">
                            <summary className="text-slate-400 text-xs cursor-pointer hover:text-slate-300 flex items-center gap-2">
                              <span className="group-open:rotate-90 transition-transform">▶</span>
                              View all preprocessing steps ({preprocessingPreviews.length})
                            </summary>
                            <div className="mt-3 grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 gap-2">
                              {preprocessingPreviews.map((preview, idx) => (
                                <div key={idx} className="text-center">
                                  <p className="text-slate-500 text-xs mb-1 truncate" title={preview.description}>
                                    {preview.step}
                                  </p>
                                  <div className="bg-slate-900/70 p-1 rounded border border-slate-700/50">
                                    {/* eslint-disable-next-line @next/next/no-img-element */}
                                    <img
                                      src={preview.imageUrl}
                                      alt={preview.description}
                                      title={preview.description}
                                      className="max-w-full max-h-20 object-contain mx-auto"
                                    />
                                  </div>
                                </div>
                              ))}
                            </div>
                          </details>
                        </div>
                      )}
                    </div>
                  )}
                </div>

                <a
                  href={result.croppedImageUrl}
                  download="qr-code.png"
                  className="mt-4 w-full py-2.5 bg-emerald-600 hover:bg-emerald-700 text-white font-semibold rounded-xl transition-colors flex items-center justify-center gap-2"
                >
                  <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4" />
                  </svg>
                  Download QR Code
                </a>
              </div>
            )}

            {/* QR Data */}
            {result && (
              <div className="bg-slate-800/50 backdrop-blur-sm p-6 rounded-2xl border border-slate-700">
                <p className="text-slate-300 font-medium mb-3">QR Code Data</p>
                <div className="bg-slate-900/50 p-4 rounded-xl">
                  <p className="text-slate-200 break-all font-mono text-sm">{result.data}</p>
                </div>
                <button
                  onClick={() => navigator.clipboard.writeText(result.data)}
                  className="mt-3 w-full py-2 bg-slate-700 hover:bg-slate-600 text-slate-300 font-medium rounded-lg transition-colors flex items-center justify-center gap-2"
                >
                  <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M8 5H6a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2v-1M8 5a2 2 0 002 2h2a2 2 0 002-2M8 5a2 2 0 012-2h2a2 2 0 012 2m0 0h2a2 2 0 012 2v3m2 4H10m0 0l3-3m-3 3l3 3" />
                  </svg>
                  Copy to Clipboard
                </button>
              </div>
            )}

            {/* Empty State */}
            {!file && !isProcessing && (
              <div className="bg-slate-800/50 backdrop-blur-sm p-12 rounded-2xl border border-slate-700 border-dashed text-center">
                <div className="w-16 h-16 mx-auto mb-4 rounded-full bg-slate-700/50 flex items-center justify-center">
                  <svg className="w-8 h-8 text-slate-500" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={1.5} d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z" />
                  </svg>
                </div>
                <p className="text-slate-400 font-medium">No image uploaded</p>
                <p className="text-slate-500 text-sm mt-1">Upload an image to detect and extract QR codes</p>
              </div>
            )}

            {/* OpenCV Status */}
            <div className="bg-slate-800/30 backdrop-blur-sm px-4 py-3 rounded-xl border border-slate-700/50">
              <div className="flex items-center gap-2 mb-2">
                <div className={`w-2 h-2 rounded-full ${cvReady ? "bg-emerald-500" : "bg-amber-500 animate-pulse"}`} />
                <span className="text-slate-400 text-sm">
                  OpenCV: {cvReady ? "Ready" : cvLoadingStatus}
                </span>
              </div>
              {!cvReady && cvLoading && (
                <div className="mt-2">
                  <div className="w-full bg-slate-700 rounded-full h-1.5">
                    <div
                      className="bg-blue-500 h-1.5 rounded-full transition-all duration-300"
                      style={{ width: `${cvLoadingProgress}%` }}
                    />
                  </div>
                  <p className="text-slate-500 text-xs mt-1">
                    {cvLoadingProgress < 30 && "Downloading library (~8MB)..."}
                    {cvLoadingProgress >= 30 && cvLoadingProgress < 90 && "Initializing WebAssembly..."}
                    {cvLoadingProgress >= 90 && "Almost ready..."}
                  </p>
                </div>
              )}
              {!cvReady && !cvLoading && (
                <p className="text-slate-500 text-xs mt-1">
                  OpenCV.js is required for advanced processing. Basic detection may still work.
                </p>
              )}
            </div>
          </div>
        </div>
      </div>
    </main>
  );
}
