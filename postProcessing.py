from matplotlib.colors import ListedColormap
from plotting import plotResults

from skimage.filters import sato, frangi, meijering
from skimage.morphology import remove_small_objects, remove_small_holes, binary_dilation, binary_erosion
import numpy as np
from matplotlib import pyplot as plt
from scipy.ndimage import binary_fill_holes

def binarize(img, thr = 0.1, plot = True):
    imgBin = img <= thr

    figures = [
        {'data': imgBin, 'title': 'binarized image', 'cmap': 'gray'},
        {'data': img, 'title': 'Segmented vessels overlay', 'cmap': 'gray', 'overlay': imgBin}
    ]

    if plot:
        plotResults(figures)

    return imgBin


def categorizeVesserls(img, thr_bigV = 0.1, plot = False):
    """
    Objective of the method is to divide the found vessels into: small and big vessels
    by using threshold.
    The method also plots intensities of the two categories, highlighted in different colors.

    """
    # Boolean masks 
    img = img < 0.99
    bigVessels = img <= thr_bigV
    background = np.isclose(img, 1.0, atol=1e-6)
    smallVessels = (~bigVessels) & (~background)

    arr = img
    # Label image: 0=background, 1=small, 2=big
    labels = np.zeros(arr.shape, dtype=np.uint8)
    labels[smallVessels] = 0
    labels[bigVessels]   = 1

    mask = bigVessels

    if plot:
        # --- Overlay plot ---
        cmap_labels = ListedColormap(["#FFFFFF", "#4EA8DE", "#E63946"])  # small=blue, big=red
        fig, ax = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)

        im0 = ax[0].imshow(arr, cmap="gray", origin="lower")
        ax[0].set_title("Original (normalized)"); ax[0].axis("off")
        fig.colorbar(im0, ax=ax[0], fraction=0.046, pad=0.04)

        ax[1].imshow(arr, cmap="gray", origin="lower")
        ax[1].imshow(labels, cmap=cmap_labels, origin="lower", alpha=0.45)
        ax[1].set_title(f"Overlay (thr_big = {thr_bigV:.2f})"); ax[1].axis("off")

        # --- Histograms per class ---
        small_vals = arr[smallVessels]
        big_vals   = arr[bigVessels]

        ax[2].hist(small_vals, bins=50, alpha=0.7, label="small", color="#4EA8DE")
        ax[2].hist(big_vals,   bins=50, alpha=0.7, label="big",   color="#E63946")
        ax[2].axvline(thr_bigV, color="k", ls="--", lw=1, label=f"thr_big={thr_bigV:.2f}")
        ax[2].set_title("Intensity histograms")
        ax[2].set_xlabel("Intensity"); ax[2].set_ylabel("Count"); ax[2].legend()

        plt.show()

    masks = {"big": bigVessels, "small": smallVessels, "background": background}
    return masks, labels
    


def enhanceVessels(img, plot = False):
    # try for tv-chambolle smoothing
    img_tv = img
    
    img_inv = 1 - img_tv  # invert so vessels are bright

    # Vesselness filtering - Sato, Frangi, Meijering
    #sigmas = np.linspace(1.5, 6, 8)  # range of expected vessel widths (in px)
    sigmas = range(1, 10, 2)
    vesselness = sato(img_inv, sigmas=sigmas, black_ridges=True)
    vesselness = (vesselness - vesselness.min()) / (vesselness.max() - vesselness.min())
    print(f"Vesselness range: min={vesselness.min():.3f}, max={vesselness.max():.3f}")

    vesselnessMei = meijering(img_tv, sigmas, black_ridges=True)
    vesselnessMei = (vesselnessMei - vesselnessMei.min()) / (vesselnessMei.max() - vesselnessMei.min())
    print(f"Vesselness range: min={vesselnessMei.min():.3f}, max={vesselnessMei.max():.3f}")
    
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
    # look for 6% brightest with inverted mask
    t = choosePercentile(img_inv, target = 0.06, lo=70, hi=98, samples = 29)
    print("t = ",t)
    #t = 0.25
    vessel_mask = vesselness >= t
    mask = vessel_mask

    # look for darkest pixels in the 6% darkest 
    tMei = choosePercentile(img_tv, target = 0.15, lo=0, hi=10, samples = 20)
    print("t mei: ", tMei)
    vessel_maskMei = vesselnessMei <= t
    maskMei = vessel_maskMei

    # Use plotResults to visualize results
    figures = [
        {'data': vesselnessMei, 'title': 'Vesselness map', 'cmap': 'magma', 'colorbar': True},
        {'data': img_tv, 'title': 'img_inv image', 'cmap': 'gray'},
        {'data': maskMei, 'title': 'Mask of enhanced vessels', 'cmap': 'gray'},
        {'data': img_tv, 'title': 'Segmented vessels overlay', 'cmap': 'gray', 'overlay': maskMei}
    ]

    if plot:
        plotResults(figures)

#    return vesselness, mask
    return vesselnessMei, maskMei

def morphologicalOps(mask, original_img, px_um = 1.0, min_obj_area_um2 = 180.0, plot = False):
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
    mask_bool = mask.astype(bool)

    # Morphological operations to clean up the mask
    mask_clean = binary_erosion(mask)
    mask_clean = remove_small_objects(mask_bool, min_size=min_obj_area_px,)  # try 100–300 px
    mask_clean = binary_dilation(mask_clean, footprint=np.ones((1,1)))
    mask_clean = remove_small_holes(mask_clean, area_threshold=min_obj_area_px)
    mask_clean = binary_fill_holes(mask_clean)
    #mask_clean = binary_erosion(mask_clean, footprint=np.ones((1,2)))
    mask_clean = binarize(mask_clean)
    # Use plotResults to visualize results
    figures1 = [
        {'data': mask, 'title': 'Before cleaning', 'cmap': 'gray'},
        {'data': mask_clean, 'title': 'After removing small objects', 'cmap': 'gray'}
    ]

    figures2 = [
        {'data': original_img, 'title': 'Original image', 'cmap': 'gray'},
        {'data': mask_clean, 'title': 'Mask of enhanced vessels', 'cmap': 'gray'},
        {'data': original_img, 'title': 'Segmented vessels overlay', 'cmap': 'gray', 'overlay': mask_clean}
    ]

    if plot:
        plotResults(figures1)
        plotResults(figures2)   

    return mask_clean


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
    
    best_p, best_diff = lo, float('inf')
    for p in np.linspace(lo, hi, samples):
        t = np.percentile(img, p)
        frac = (img >= t).mean()
        diff = abs(frac - target)
        if diff < best_diff:
            best_diff = diff
            best_p = p

    return np.percentile(img, best_p)


def plot_linear_hist_excl_bg(img, bins=100, bg_value=1.0, bg_tol=1e-6, bg_threshold=None, title=None):
    """
    Plot a linear histogram of intensities excluding background.

    Parameters
    ----------
    img : np.ndarray or xarray.DataArray
        Normalized image in [0,1].
    bins : int
        Number of histogram bins.
    bg_value : float
        Background value (use 1.0 for white background).
    bg_tol : float
        Tolerance around bg_value when using isclose.
    bg_threshold : float or None
        If set (e.g., 0.98), exclude pixels >= bg_threshold instead of exact isclose.
    title : str or None
        Plot title.
    """
    arr = img.values if hasattr(img, "values") else img
    arr = np.asarray(arr, dtype=np.float32)

    mask = np.isfinite(arr)
    if bg_threshold is not None:
        mask &= (arr < bg_threshold)        # drop near-white tail
    else:
        mask &= ~np.isclose(arr, bg_value, atol=bg_tol)

    vals = arr[mask]
    if vals.size == 0:
        print("No non-background pixels to plot.")
        return

    plt.figure(figsize=(6,4))
    plt.hist(vals, bins=bins, edgecolor="black")
    plt.xlabel("Intensity")
    plt.ylabel("Count")          # linear scale by default
    plt.xlim(0, 1)
    if title:
        plt.title(title)
    plt.tight_layout()
    plt.show()