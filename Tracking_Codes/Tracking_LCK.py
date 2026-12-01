import numpy as np
import cv2
from matplotlib import pyplot as plt

x, y, box_w, box_h = 0, 0, 0, 0
roi_defined = False


def define_ROI(event, mx, my, flags, param):
    global x, y, box_w, box_h, roi_defined
    if event == cv2.EVENT_LBUTTONDOWN:
        x, y = mx, my
        roi_defined = False
    elif event == cv2.EVENT_LBUTTONUP:
        x2, y2 = mx, my
        box_w = abs(x2 - x)
        box_h = abs(y2 - y)
        x = min(x, x2)
        y = min(y, y2)
        roi_defined = box_w > 1 and box_h > 1


# Linear Normalisation on [0,1]
def linear_mapping(img):
    return (img - img.min()) / (img.max() - img.min())


# Piecewise Linear Normalisation on [0,1]
# to set null value to 0.5 (for signed values)
def piecewise_linear_mapping(img, clip_percentile):
    arr = np.real(img).astype(np.float64)
    # Symmetric bounds robust to extreme values
    bound = np.percentile(np.abs(arr), clip_percentile)
    if bound < 1e-12:
        return np.full_like(arr, 0.5, dtype=np.float64)
    clipped = np.clip(arr, -bound, bound)
    return 0.5 * (clipped / bound) + 0.5


# Pre-processing RoI before FT Calculation
def normalise_ROI(roi):
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float64)
    roi_norm = (roi_gray - roi_gray.mean()) / (
        roi_gray.std() + np.finfo(np.float64).eps
    )  # Centering and Normalisation
    # Creation of the 2d image sin(pi.x/w)sin(pi.y/h)
    h, w = roi_gray.shape
    ang_h = np.linspace(0, np.pi, h)
    ang_w = np.linspace(0, np.pi, w)
    sine_img = np.outer(np.sin(ang_h), np.sin(ang_w))
    roi_norm = roi_norm * sine_img  # modulation of the ROI by sine function
    return roi_norm


# Creation of the target kernel (expected result of correlation)
# By default a 2d Gaussian kernel centered on the RoI
def define_target_kernel(input_roi, sigma):
    h, w = input_roi.shape
    x = np.arange(w)
    y = np.arange(h).reshape(-1, 1)
    x0 = w // 2
    y0 = h // 2
    target_kernel = np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2.0 * sigma**2))
    return target_kernel


# Write here the training of correlation kernel
# (One single image is used in the initial code)
def train_correlation_kernel(roi_norm, target_kernel, reg):
    G = np.fft.fft2(target_kernel)
    F = np.fft.fft2(roi_norm)

    # Correlation filter in the frequency domain, with regularisation
    denom = F * np.conjugate(F) + reg
    H = (G * np.conjugate(F)) / denom

    # Spatial filter with re-centering for visualisation
    h_spatial = np.fft.fftshift(np.real(np.fft.ifft2(H)))
    h_display = piecewise_linear_mapping(h_spatial, 99.0)

    plt.figure(figsize=(10, 5))

    plt.subplot(231)
    plt.imshow(np.log1p(np.abs(np.fft.fftshift(F))), cmap="gray")
    plt.title("FT RoI")

    plt.subplot(232)
    plt.imshow(np.log1p(np.abs(np.fft.fftshift(G))), cmap="gray")
    plt.title("FT Target")

    plt.subplot(233)
    plt.imshow(np.log1p(np.abs(np.fft.fftshift(H))), cmap="gray")
    plt.title("FT Filter")

    plt.subplot(234)
    plt.imshow(roi_norm, cmap="gray")
    plt.title("Spatial RoI")

    plt.subplot(235)
    plt.imshow(target_kernel, cmap="gray")
    plt.title("Spatial Target")

    plt.subplot(236)
    plt.imshow(h_display, cmap="gray")
    plt.title("Spatial Filter")

    plt.tight_layout()
    plt.show()
    return H


cap = cv2.VideoCapture("/home/antoine/Sequences/VOT-Sunshade.mp4")

# take first frame of the video
ret, frame = cap.read()
# load the image, clone it, and setup the mouse callback function
clone = frame.copy()
cv2.namedWindow("First image")
cv2.setMouseCallback("First image", define_ROI)

# keep looping until the 'q' key is pressed
while True:
    # display the image and wait for a keypress
    cv2.imshow("First image", frame)
    key = cv2.waitKey(1) & 0xFF
    # if the ROI is defined, draw it!
    if roi_defined:
        # draw a green rectangle around the region of interest
        cv2.rectangle(frame, (x, y), (x + box_w, y + box_h), (0, 255, 0), 2)
    # else reset the image...
    else:
        frame = clone.copy()
    # if the 'q' key is pressed, break from the loop
    if key == ord("q"):
        break


# set up the ROI for tracking
frame_h, frame_w = frame.shape[:2]
x = int(np.clip(x, 0, max(0, frame_w - box_w)))
y = int(np.clip(y, 0, max(0, frame_h - box_h)))
roi = frame[y : y + box_h, x : x + box_w]
roi_norm = normalise_ROI(roi)

# Important Parameters
sigma = 3.0
reg = 1e-4

target_kernel = define_target_kernel(roi_norm, sigma)
target_kernel_norm = (target_kernel - target_kernel.mean()) / (
    target_kernel.std() + np.finfo(np.float64).eps
)

output_kernel = train_correlation_kernel(roi_norm, target_kernel_norm, reg)

cpt = 1
while True:
    ret, frame = cap.read()
    if not ret:
        break
    x = int(np.clip(x, 0, max(0, frame_w - box_w)))
    y = int(np.clip(y, 0, max(0, frame_h - box_h)))
    roi = frame[y : y + box_h, x : x + box_w]
    if roi.size == 0 or roi.shape[0] < 2 or roi.shape[1] < 2:
        break
    roi_norm = normalise_ROI(roi)
    F = np.fft.fft2(roi_norm)
    Gout = output_kernel * F
    gout = piecewise_linear_mapping(np.abs(np.fft.ifft2(Gout)), 99.0)
    cv2.imshow("current correlation map", gout)
    max_pos = np.where(gout == np.max(gout))
    dy = int(np.mean(max_pos[0]) - gout.shape[0] / 2)
    dx = int(np.mean(max_pos[1]) - gout.shape[1] / 2)
    x = int(np.clip(x + dx, 0, max(0, frame_w - box_w)))
    y = int(np.clip(y + dy, 0, max(0, frame_h - box_h)))
    frame_tracked = cv2.rectangle(
        frame.copy(), (x, y), (x + box_w, y + box_h), (255, 0, 0), 2
    )
    cv2.imshow("Sequence", frame_tracked)
    k = cv2.waitKey(60) & 0xFF
    if k == 27:
        break
    elif k == ord("s"):
        cv2.imwrite("Corr_map_%04d.png" % cpt, (gout * 255.0).astype(np.uint8))
        cv2.imwrite("Frame_%04d.png" % cpt, frame_tracked)
    cpt += 1

cv2.destroyAllWindows()
cap.release()
