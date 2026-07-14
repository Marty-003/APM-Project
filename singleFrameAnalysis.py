# using env_mia environment
import __main__
import os
import matplotlib
from matplotlib.colors import BoundaryNorm, ListedColormap
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
matplotlib.use("TkAgg")   # use Tk backend to avoid Qt error
import xarray as xr
import numpy as np
from scipy.ndimage import binary_dilation, spline_filter
from skimage.restoration import denoise_bilateral, denoise_nl_means, estimate_sigma
from skimage.filters import sato, frangi, meijering, threshold_otsu
from skimage.restoration import denoise_tv_chambolle
from skimage.morphology import remove_small_objects, remove_small_holes, binary_erosion, binary_dilation


# --- Path to your file ---
path = 'C:/Users/natal/Documents/APM_Kidney_Project/'
filename = path + '20241011b_control_f_vehicle_adult.nc' 
filename = path + 'images/fromOleg/20241011b_control_f_vehicle_adult.nc'

pathImages = path + 'images/fromOleg/'

def viewImages(path):
    """
    Display all .nc images in the specified folder in a single window with 4 columns and 2 rows,
    including a color bar next to each plot.

    Parameters:
        path (str): The directory path containing .nc image files.

    Returns:
        list: List of .nc image filenames found in the directory.
    """
    
    # View all .nc images in the specified folder - there are 8 images
    image_files = [f for f in os.listdir(path) if f.endswith('.nc')]

    # Read and display in one window all images 4 columns, 2 rows
    fig, axes = plt.subplots(nrows=2, ncols=4, figsize=(14, 6), gridspec_kw={'wspace': 0.6, 'hspace': 0.4})
    axes = axes.flatten()
    for ax, img_file in zip(axes, image_files):
        ds = xr.open_dataset(os.path.join(path, img_file))
        img = ds["tlsc"]
        im = ax.imshow(img, cmap="gray", origin="lower", aspect='equal')
        ax.set_title(f"{img_file}", fontsize=8)
        ax.axis('off')  # Hide axes for better visualization

        # Add a color bar next to each plot
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=8)

    #plt.tight_layout()
    plt.show()

    return image_files

def openAndShowOneFrame(filename):
    """
    Open and display a single frame from the dataset. 
    Does simple analysis and plotting.

    Parameters:
        filename (str): Path to the .nc dataset file.
    Returns:
        xarray.Dataset: The opened dataset.
        """
    # Read and open dataset
    ds = xr.open_dataset(filename)
    print(ds)
    px_um = float(ds.attrs.get("pixel_width_um", 1.0))
    
    # Extract data array and convert to float32
    da = ds["tlsc"].astype("float32")

        
    # Compute and print statistics
    vals = ds["tlsc"].values.flatten()
    print("Mean:", vals.mean())
    print("Median:", np.median(vals))
    print("Std dev:", vals.std())
    print("Min:", vals.min(), "Max:", vals.max())

    # Categorize into zones based on intensity
    bins = [0.09, 0.129, 0.1317, 0.15, 0.28]
    labels = ["Loop (fast flow)", "Smaller vessels", "Static tissue", "Big static"]
    zones = np.digitize(da, bins, right=True)
    
    cmap = ListedColormap(["#2b83ba", "#abdda4", "#ffffbf", "#fdae61"])  # 4 colors

    # Prepare figures for plotting
    figures = [
        {'data': ds["tlsc"].values, 'title': "TLSC mean image - original", 'cmap': "gray", 'colorbar': True},
        {'data': np.histogram(ds["tlsc"].values, bins=100)[0], 
         'title': "Histogram of tlsc intensities", 'cmap': None},
        {'data': zones, 'title': "TLSC categories (flow zones)", 'cmap': cmap, 'colorbar': True}
    ]

    # Use plotResults to display the plots
    #plotResults(figures)

    return ds, da, px_um

def percentNorm(img, p_lo = 1, p_hi = 70):
    """
    Normalize image based on given percentiles.
    Parameters:
        img (ndarray): Input image array.
        p_lo (float): Lower percentile for clipping.
        p_hi (float): Upper percentile for clipping.
    Returns:
        ndarray: Normalized image array.
    """

    # Normalize image based on percentiles
    lo, hi = np.nanpercentile(img, [p_lo, p_hi])   # robust to bright artifacts
    imgc = np.clip(img, lo, hi)
    imgn = (imgc - lo) / max(1e-8, (hi - lo))
    return imgn

def choosePercentile(img, target = 0.06, lo = 70, hi = 98, samples = 29):
    """
    Choose the best percentile threshold such that the fraction of pixels above that threshold
    is as close as possible to the target fraction.
    Parameters:
        img (ndarray): Input image array.
        target (float): Target fraction of pixels to be above the threshold.
        lo (int): Lower bound of percentile search range.
        hi (int): Upper bound of percentile search range.
    Returns:
        float: The percentile value that gives the closest fraction to the target.
    """
    
    arr = img.values if hasattr(img, 'values') else img
    arr = np.asarray(arr).ravel()
    arr = arr[np.isinfinite(arr)]  # Remove NaN and Inf values
    if arr.size == 0:
        raise ValueError("Input image contains only NaN or Inf values.")

    # Initialize best percentile and difference
    best = (None, None, None) # (threshold, percentile, fraction)
    best_diff = float('inf')
    for p in np.linspace(lo, hi, int(samples)):
        t = np.percentile(arr, p)
        frac = (arr >= t).mean()
        diff = abs(frac - target)
        if diff < best_diff:
            best_diff = diff
            best = (float(t), float(p), float(frac))
            
    return best

def normalizeWithThreshold(da):
    """
    Preprocess a single frame dataset.
    Parameters:
        da (xarray.Dataset): Input dataset containing the image data. (as type float32)

    Returns:        
        xarray.Dataset: The original dataset.
        ndarray: The normalized image data.

    """

    # Normalize
    thr = 0.1334 # threshold to clip static tissue
    da_norm = da.where(da <= thr, thr)
    da_norm = (da_norm - da_norm.min()) / (da_norm.max() - da_norm.min())

    figures = [
        {'data': da_norm, 'title': "TLSC mean image - normalized", 'cmap': "gray", 'vmin': 0, 'vmax': 1},
        {'data': da, 'title': "Original TLSC image", 'cmap': "plasma", 'colorbar': True}
    ]
    
    #plotResults(figures)

    return da_norm

def normalizeWithPercentile(da):
    """
    Normalize a single frame dataset using 1st and 99th percentiles.
    Parameters: 
        da (xarray.DataArray): DataArray containing the image data. (float32)
    Returns:
        ndarray: The normalized image data.
    
    """
    #img = da.values  
    # extracts raw numpy values
    print("Data type:", da.dtype)
    img = da.astype("float32")
    # Normalization 0-1
    lo, hi = np.nanpercentile(img, [1, 99])   # robust to bright artifacts
    imgc = np.clip(img, lo, hi)
    imgn = (imgc - lo) / (hi - lo)

    # Use plotResults to display before and after normalization
    figures = [
        {'data': img, 'title': "Original TLSC image", 'cmap': "plasma", 'colorbar': True},
        {'data': imgn, 'title': "Normalized (0–1)", 'cmap': "plasma", 'colorbar': True}
    ]
    #plotResults(figures)

    return imgn

def smoothSF(ds_normalized):
    """
    Apply various smoothing techniques to the normalized single frame image.
    Parameters:
        ds_normalized (xarray.DataArray): Normalized image data.
        
    Returns:
        tuple: Smoothed images using different techniques.

    Methods applied:
        - Bilateral filter
        - Non-local means
        - TV-Chambolle smoothing
        - B-spline smoothing
        - FFT low-pass filtering    

    Tested: bilateral filter
    To implement: Wavelet, diffusion-based, matched filtering, vesselness-based approaches (from the article)
    TODO: compare all methods and choose the best one
    """

    # Extract numpy array from xarray DataArray
    imgn = ds_normalized.values

    # Bilateral / non-local means
    img_bilat = denoise_bilateral(imgn, sigma_color=0.05, sigma_spatial=2, channel_axis=None)
    print(f"Bilateral range: min={img_bilat.min():.3f}, max={img_bilat.max():.3f}")

    sigma_est = np.mean(estimate_sigma(imgn, channel_axis=None))
    patch_kw = dict(patch_size=5, patch_distance=6, channel_axis=None)
    img_nlm = denoise_nl_means(imgn, h=1.15 * sigma_est, fast_mode=True, **patch_kw)
    print(f"Non-local means range: min={img_nlm.min():.3f}, max={img_nlm.max():.3f}")

    figures1 = [
        {'data': imgn, 'title': "Original normalized", 'cmap': "gray", 'colorbar': True},
        {'data': img_bilat, 'title': "Bilateral filter", 'cmap': "gray", 'colorbar': True},
        {'data': img_nlm, 'title': "Non-local means", 'cmap': "gray", 'colorbar': True}
    ]
    #plotResults(figures1)

    # TV-Chambolle smoothing
    img_tv = denoise_tv_chambolle(imgn, weight=0.07)
    #img_tv = percentNorm(img_tv, 1, 99) # normalize again after smoothing

    # B-spline smoothing
    img_bspline = spline_filter(imgn, order=3)

    # FFT low-pass filtering
    F = np.fft.fft2(imgn)
    Fshift = np.fft.fftshift(F)
    rows, cols = imgn.shape
    crow, ccol = rows // 2, cols // 2
    radius = 50
    mask = np.zeros((rows, cols), dtype=np.float32)
    Y, X = np.ogrid[:rows, :cols]
    dist = np.sqrt((X - ccol)**2 + (Y - crow)**2)
    mask[dist <= radius] = 1

    F_low = Fshift * mask
    F_ishift = np.fft.ifftshift(F_low)
    img_fft = np.fft.ifft2(F_ishift)
    img_fft = np.abs(img_fft)
    img_fft = (img_fft - img_fft.min()) / (img_fft.max() - img_fft.min())

    figures2 = [
        {'data': imgn, 'title': "Original normalized", 'cmap': "gray", 'colorbar': True},
        #{'data': img_tv, 'title': "TV-Chambolle ", 'cmap': "gray", 'colorbar': True},
        {'data': img_bspline, 'title': "B-spline smoothing", 'cmap': "gray", 'colorbar': True},
        #{'data': img_fft, 'title': "FFT low-pass", 'cmap': "gray", 'colorbar': True}
    ]
    plotResults(figures2)

    return img_bilat, img_nlm, img_tv, img_bspline, img_fft

def enhanceVessels(img):
    # try for tv-chambolle smoothing
    img_tv = img
    
    img_inv = 1 - img_tv  # invert so vessels are bright

    # Vesselness filtering - Sato, Frangi, Meijering
    sigmas = np.linspace(1.5, 6, 8)  # range of expected vessel widths (in px)
    vesselness = sato(img_inv, sigmas=sigmas, black_ridges=False)
    vesselness = (vesselness - vesselness.min()) / (vesselness.max() - vesselness.min())
    print(f"Vesselness range: min={vesselness.min():.3f}, max={vesselness.max():.3f}")
    
    #Statistics
    vals = vesselness.flatten()
    print("Mean:", vals.mean())

    # Compile a histogram of intensities in the vesselness
    hist, bin_edges = np.histogram(vesselness, bins=100)
    figures = [
        {'data': vesselness, 'title': 'Vesselness map', 'cmap': 'magma', 'colorbar': True}
    ]

    # Plot histogram separately as a bar plot
    #plt.figure(figsize=(6, 4))
    #plt.bar(bin_edges[:-1], hist, width=np.diff(bin_edges), edgecolor="black", align="edge")
    #plt.title("Histogram of vesselness intensities")
    #plt.xlabel("Intensity")
    #plt.ylabel("Frequency")
    #plt.show()

    #plotResults(figures)

    # Simple thresholding to create a binary mask
    #t = choosePercentile(vesselness, target=0.05, lo=90, hi=99)
    t = choosePercentile(img_inv, target = 0.06, lo=70, hi=98)
    vessel_mask = vesselness >= t
    mask = vessel_mask

    # Use plotResults to visualize results
    figures = [
        {'data': vesselness, 'title': 'Vesselness map', 'cmap': 'magma', 'colorbar': True},
        {'data': img_tv, 'title': 'Smoothed image', 'cmap': 'gray'},
        {'data': mask, 'title': 'Mask of enhanced vessels', 'cmap': 'gray'},
        {'data': img_tv, 'title': 'Segmented vessels overlay', 'cmap': 'gray', 'overlay': mask}
    ]
    plotResults(figures)

    return vesselness, mask

def morphologicalOps(mask, original_img, px_um = 1.0, min_obj_area_um2 = 180.0):
    """
    Post-processing: Apply morphological operations to clean up the vessel mask.
    Parameters:
        mask (ndarray): Binary mask of vessels. 
        original_img (ndarray): Original image for overlay visualization.
        px_um (float): Pixel size in micrometers.
        min_obj_area_um2 (float): Minimum object area in square micrometers to keep.
    Returns:
        ndarray: Cleaned binary mask after morphological operations.
        """
    # 1 px area in µm²
    min_obj_area_px = int(np.ceil(min_obj_area_um2 / (px_um**2)))

    # Morphological operations to clean up the mask
    #mask_clean = binary_erosion(mask)
    #mask_clean = remove_small_objects(mask_clean, min_size=min_obj_area_px)  # try 100–300 px
    
    # bSpline
    mask_clean = remove_small_objects(mask, min_size=min_obj_area_px)  # try 100–300 px
    mask_clean = binary_dilation(mask_clean, footprint=np.ones((3,3)))
    mask_clean = remove_small_holes(mask_clean, area_threshold=min_obj_area_px)

    # Use plotResults to visualize results
    figures1 = [
        {'data': mask, 'title': 'Before cleaning', 'cmap': 'gray'},
        {'data': mask_clean, 'title': 'After removing small objects', 'cmap': 'gray'}
    ]
    plotResults(figures1)

    figures2 = [
        {'data': original_img, 'title': 'Original image', 'cmap': 'gray'},
        {'data': mask_clean, 'title': 'Mask of enhanced vessels', 'cmap': 'gray'},
        {'data': original_img, 'title': 'Segmented vessels overlay', 'cmap': 'gray', 'overlay': mask_clean}
    ]
    plotResults(figures2)

    return mask_clean

def plotResults(figures):
    """
    Generalized function to handle plotting of figures.
    
    Parameters:
        figures (list): A list of dictionaries, where each dictionary contains the following keys:
            - 'data': The data to be plotted (e.g., image, mask, etc.).
            - 'title': Title of the plot.
            - 'cmap': Colormap to be used for the plot (optional, default is None).
            - 'alpha': Transparency level for overlay plots (optional, default is 1.0).
            - 'colorbar': Boolean indicating whether to add a colorbar (optional, default is False).
            - 'overlay': Data to overlay on the main plot (optional, default is None).
    """
    num_plots = len(figures)
    fig, axes = plt.subplots(1, num_plots, figsize=(6 * num_plots, 6))
    if num_plots == 1:
        axes = [axes]  # Ensure axes is iterable for a single plot

    for ax, fig_data in zip(axes, figures):
        data = fig_data.get('data')
        title = fig_data.get('title', '')
        cmap = fig_data.get('cmap', None)
        alpha = fig_data.get('alpha', 1.0)
        colorbar = fig_data.get('colorbar', False)
        overlay = fig_data.get('overlay', None)

        im = ax.imshow(data, cmap=cmap, alpha=alpha)
        ax.set_title(title)
        ax.axis('off')  # Hide axes for better visualization

        if colorbar:
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        if overlay is not None:
            ax.imshow(overlay, cmap='gray', alpha=0.4)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    """
    Main function to run single frame analysis.
    Steps:
    1. Open and show one frame from the dataset.
    2. Normalize to [0-1].
    3. Apply smoothing techniques.
    4. Normalize the single frame with percentile for comparable results.
    5. Vessel enhancement in the normalized image.
    6. Apply morphological operations to clean up the vessel mask.
    7. Optionally view all .nc images in a specified folder.
    """

    # 1. Open and show one frame
    ds_single, da_single, px_um = openAndShowOneFrame(filename)

    # 2. Normalize the single frame
    da_norm = normalizeWithThreshold(da_single)

    # 3. Apply smoothing techniques
    img_bilat, img_nlm, img_tv, img_bspline, img_fft = smoothSF(da_norm)

    # 4. Normalize the single frame with percentile for comparable results
    #postSmoothNorm = normalizeWithPercentile(img_tv)
    postSmoothNorm = normalizeWithPercentile(img_bspline)

    # 5. Vessel enhancement in the normalized image
    vessels, mask = enhanceVessels(postSmoothNorm)

    # 6. Apply morphological operations to clean up the vessel mask
    mask_clean = morphologicalOps(mask, ds_single["tlsc"].values, px_um = px_um)
    
    #images = viewImages(pathImages)
    