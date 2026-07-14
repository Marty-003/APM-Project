# using env_mia environment
import __main__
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
path = 'D:/APM_Project/'
filename = path + '20241011b_control_f_vehicle_adult.nc' 
filename = path + 'timeAveragedtLSC/20241011b_control_f_vehicle_adult.nc'

def openAndShowOneFrame(filename):
    # Read and open dataset
    ds = xr.open_dataset(filename)
    print(ds)
    
    # Show the mean image
    ds["tlsc_tmean"].plot(cmap="inferno") 
    #plt.imshow(ds["tlsc_tmean"], cmap="inferno")
    plt.title("TLSC mean image - RAW")

    # Compute and display histogram of intensities
    hist, bin_edges = np.histogram(ds["tlsc_tmean"].values, bins=100)
    plt.figure()
    plt.plot(bin_edges[:-1], hist)
    plt.title("Histogram of tlsc_tmean intensities")
    plt.xlabel("Intensity")
    plt.ylabel("Frequency")
    #plt.show()

    return ds

def preprocessSingleFrame(ds):
    da = ds["tlsc_tmean"].astype("float32")
    
    # Normalize
    #thr_loop = 0.46
    #da_norm = da.where(da <= thr_loop, thr_loop)
    
    thr = 0.15 # threshold to clip static tissue
    da_norm = da.where(da <= thr, thr)
    da_norm = (da_norm - da_norm.min()) / (da_norm.max() - da_norm.min())

    plt.figure(figsize=(7, 6))
    #plt.imshow(da_norm, cmap="gray", origin="lower", vmin=0, vmax=1)
    plt.title("TLSC mean image - normalized")
    
    # Compute and print statistics
    vals = ds["tlsc_tmean"].values.flatten()
    print("Mean:", vals.mean())
    print("Median:", np.median(vals))
    print("Std dev:", vals.std())
    print("Min:", vals.min(), "Max:", vals.max())

    # Categorize into zones based on intensity
    bins = [0.09, 0.13, 0.14, 0.20, 0.28]
    labels = ["Loop (fast flow)", "Smaller vessels", "Static tissue", "Big static"]
    zones = np.digitize(da, bins, right=True)
    
    cmap = ListedColormap(["#2b83ba", "#abdda4", "#ffffbf", "#fdae61"])  # 4 colors
    norm = BoundaryNorm(bins, cmap.N, clip=True)

    plt.figure()
    im = plt.imshow(da, cmap="plasma", origin="lower")
    plt.colorbar(im, label="tlsc_tmean")
    plt.title("Original TLSC image")
    #plt.show()

    plt.figure()
    im2 = plt.imshow(zones, cmap=cmap, origin="lower")
    plt.colorbar(im2, ticks=np.arange(1, len(labels)+1),
                label="Category", format=lambda x, _: labels[int(x)-1])
    plt.title("TLSC categories (flow zones)")
    #plt.show()

    return ds

def normalizeSingleFrame(ds):
    # Simple segmentation based on intensity thresholds
    da = ds["tlsc_tmean"].astype("float32")
    img = da.values # extracts raw numpy values

    # how much one px is in micrometers - if defined in attributes
    px_um = float(ds.attrs.get("pixel_width_um", 1.0))
    print(f"Loaded image shape: {img.shape}, pixel width = {px_um:.2f} µm")

    # Normalization 0-1
    lo, hi = np.nanpercentile(img, [1, 99])   # robust to bright artifacts
    imgc = np.clip(img, lo, hi)
    imgn = (imgc - lo) / (hi - lo)

    # View before and after 
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))

    # --- left: original image ---
    im0 = ax[0].imshow(img, cmap="plasma", origin="lower")
    ax[0].set_title("Original TLSC image")
    fig.colorbar(im0, ax=ax[0], label="tlsc_tmean")

    # --- right: normalized image ---
    im1 = ax[1].imshow(imgn, cmap="plasma", origin="lower")
    ax[1].set_title("Normalized (0–1)")
    fig.colorbar(im1, ax=ax[1], label="Normalized intensity")

    plt.tight_layout()
    #plt.show()

    return imgn

def smoothSF(ds_normalized):
    imgn = ds_normalized

    # bilateral / non-local means
        # sigma_color controls how much intensity difference is tolerated
        # sigma_spatial controls spatial smoothing radius (in pixels)
    img_bilat = denoise_bilateral(imgn, sigma_color=0.05, sigma_spatial=2, channel_axis=None)
    print(f"Bilateral range: min={img_bilat.min():.3f}, max={img_bilat.max():.3f}")

    # estimate global noise sigma
    sigma_est = np.mean(estimate_sigma(imgn, channel_axis=None))
    patch_kw = dict(patch_size=5,      # 5×5 patch
                    patch_distance=6,  # search radius
                    channel_axis=None)
    img_nlm = denoise_nl_means(imgn, h=1.15 * sigma_est, fast_mode=True, **patch_kw)
    print(f"Non-local means done ✅  range: min={img_nlm.min():.3f}, max={img_nlm.max():.3f}")


    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    im0 = ax[0].imshow(imgn, cmap="gray", origin="lower"); ax[0].set_title("Original normalized")
    im1 = ax[1].imshow(img_bilat, cmap="gray", origin="lower"); ax[1].set_title("Bilateral filter")
    im2 = ax[2].imshow(img_nlm, cmap="gray", origin="lower"); ax[2].set_title("Non-local means")
    for i, im in enumerate([im0, im1, im2]):
        fig.colorbar(im, ax=ax[i], fraction=0.046, pad=0.04)
    plt.tight_layout()
    #plt.show()

    # gaussian; median; tv-chambolle;
    img_tv = denoise_tv_chambolle(imgn, weight=0.05)
    
    # bSpline; wavelet; 
    img_bspline = spline_filter(imgn, order=3)

    # fft; 
    F = np.fft.fft2(imgn)
    Fshift = np.fft.fftshift(F)
    magnitude_spectrum = np.log(np.abs(Fshift) + 1)

    rows, cols = imgn.shape
    crow, ccol = rows // 2, cols // 2
    # create a mask first, center square is 1, remaining all zeros
    radius = 50   # try 20–80 depending on image size
    mask = np.zeros((rows, cols), dtype=np.float32)
    Y, X = np.ogrid[:rows, :cols]
    dist = np.sqrt((X - ccol)**2 + (Y - crow)**2)
    mask[dist <= radius] = 1

    F_low = Fshift * mask

    F_ishift = np.fft.ifftshift(F_low)
    img_fft = np.fft.ifft2(F_ishift)
    img_fft = np.abs(img_fft)
    img_fft = (img_fft - img_fft.min()) / (img_fft.max() - img_fft.min())

    # Plot and compare: tv-chambolle and b-spline and fft
    fig, ax = plt.subplots(1, 4, figsize=(18, 5))

    vmin, vmax = 0, 1  # common range for all

    im0 = ax[0].imshow(imgn, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
    ax[0].set_title("Original normalized")
    im1 = ax[1].imshow(img_tv, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
    ax[1].set_title("TV-Chambolle")
    im2 = ax[2].imshow(img_bspline, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
    ax[2].set_title("B-spline smoothing")
    im3 = ax[3].imshow(img_fft, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
    ax[3].set_title("FFT low-pass")

    for i, im in enumerate([im0, im1, im2, im3]):
        fig.colorbar(im, ax=ax[i], fraction=0.046, pad=0.04)

    plt.tight_layout()
    #plt.show()

    return img_bilat, img_nlm, img_tv, img_bspline, img_fft

def enhanceVessels(img):
    # try for tv-chambolle smoothing
    img_tv = img
    img_inv = 1 - img_tv  # invert so vessels are bright


    # Vesselness filtering - Sato, Frangi, Meijering
    sigmas = np.linspace(1, 8, 10)  # range of expected vessel widths (in px)
    vesselness = sato(img_inv, sigmas=sigmas, black_ridges=False)
    vesselness = (vesselness - vesselness.min()) / (vesselness.max() - vesselness.min())

    # Visualize vesselness
    plt.imshow(vesselness, cmap='magma'); 
    plt.title('Vesselness map'); 
    plt.show()

    # Simple thresholding to create a binary mask
#    t = threshold_otsu(vesselness)
#    mask = vesselness >= t  
    t = np.percentile(vesselness, 92) 
    mask = vesselness >= t

    # Visualize mask - overlay on original image
    fig, ax = plt.subplots(1, 3, figsize=(18, 6))
    ax[0].imshow(img_tv, cmap='gray')
    ax[0].set_title('Smoothed image (TV-Chambolle)')
    ax[1].imshow(mask, cmap='gray')
    ax[1].set_title('mask of enhanced vessels')
    ax[2].imshow(img_tv, cmap='gray')
    ax[2].imshow(mask, cmap='grey', alpha=0.4)
    ax[2].set_title('Segmented vessels overlay')
    plt.show()

    #plt.imshow(img_tv, cmap='gray')
    #plt.imshow(mask, cmap='grey', alpha=0.4)
    #plt.title('Segmented vessels overlay')
    #plt.show()

    return vesselness, mask

def morphologicalOps(mask):
    # Morphological operations to clean up the mask
    mask_clean = binary_erosion(mask)

    mask_clean = remove_small_objects(mask, min_size=200)  # try 100–300 px
    #mask_clean = remove_small_holes(mask_clean, area_threshold=200)

    #mask_clean = binary_dilation(mask, iterations=2)
    
    fig, ax = plt.subplots(1,2, figsize=(10,4))
    ax[0].imshow(mask, cmap='gray')
    ax[0].set_title("Before cleaning")
    ax[1].imshow(mask_clean, cmap='gray')
    ax[1].set_title("After removing small objects")
    plt.show()

    fig, ax = plt.subplots(1, 3, figsize=(18, 6))
    ax[0].imshow(img_tv, cmap='gray')
    ax[0].set_title('Smoothed image (TV-Chambolle)')
    ax[1].imshow(mask_clean, cmap='gray')
    ax[1].set_title('mask of enhanced vessels')
    ax[2].imshow(img_tv, cmap='gray')
    ax[2].imshow(mask_clean, cmap='grey', alpha=0.4)
    ax[2].set_title('Segmented vessels overlay')
    plt.show()

    return mask_clean

# Methods for datasets 

def openDataSet(filename):
# --- Open dataset and load tlsc ---
    #ds = Dataset(filename, 'r')
    ds = xr.open_dataset(
        filename, 
        engine="h5netcdf",
        chunks={"t": 64, "y": 512, "x": 512},
        decode_times=False,
        mask_and_scale=True,
    )

    tlsc = ds.variables['tlsc']  # shape: (time, y, x)
    print("tlsc shape:", tlsc.shape, "dtype:", tlsc.dtype)

    # Time is in nanoseconds. Convert to seconds and assign to ds:
    ds = ds.assign_coords(t = ds.t.astype(float)*1e-9)
    # Now time is in seconds

    # Convert to numpy array
    var = ds["tlsc"]
    data = np.array(tlsc)
    T = data.shape[0]

    # Use full raw range of the data
    vmin, vmax = data.min(), data.max()
    print("Raw intensity range:", vmin, "to", vmax)

    # How long is the recording?
    recording_duration = ds.t.max() - ds.t.min()
    print("Recording duration (seconds):", recording_duration)

    return ds, tlsc, data, T, vmin, vmax

def plotSlider(ds, tlsc, data, T, vmin, vmax):
    # --- Plot first frame ---
    plt.figure(figsize=(7, 6))
    ax_img = plt.axes([0.10, 0.15, 0.80, 0.80])
    im = ax_img.imshow(data[0], vmin=vmin, vmax=vmax, origin='lower', cmap = 'grey')
    ax_img.set_title(f"Frame 0 / {T-1}")
    plt.colorbar(im, ax=ax_img, fraction=0.046, pad=0.04)

    data = np.array(tlsc)

    # --- Slider for browsing time frames ---
    if T > 1:
        ax_slider = plt.axes([0.10, 0.05, 0.80, 0.03])
        slider = Slider(ax_slider, 'Frame', 0, T-1, valinit=0, valstep=1)

        def update(val):
            idx = int(slider.val)
            im.set_data(data[idx])
            ax_img.set_title(f"Frame {idx} / {T-1}")
            plt.draw()

        slider.on_changed(update)

    plt.show()

def plotMeanVersion1(ds, T, data): 
    # ---- Mean across time -> mean image ----
    ds = ds.assign_coords(t = ds.t.astype(float)*1e-9)
    mean_image = data.mean(axis=0)     # (y, x)
    print("Mean image shape:", mean_image.shape)

    # ---- Plot it ----
    plt.figure(figsize=(6, 5))
    plt.imshow(mean_image, cmap="gray", origin="lower")
    plt.colorbar(label="Mean intensity")
    plt.title("Mean of tlsc over all frames")
    plt.show()

    ds.close()

    return mean_image

def plotMeanOleg(ds):
    mean_image = ds['tlsc'].mean('t').plot.imshow() #  we see darker regions, representing surface vessels, and other details
    var = "tlsc"

    plt.figure(figsize=(7, 6))
    plt.imshow(mean_image, cmap="gray", origin="lower")
    plt.title(f"{var} – mean over time")
    plt.colorbar(label="mean intensity")
    plt.axis("off")
    plt.show()

    ds.close()
    return mean_image

def plotMeanVersion2(obj, T, data):
    # ---- Mean across time -> mean image ----
    print("Plotting mean image (version 2)")
    # Accept DataArray or Dataset
    if isinstance(obj, xr.DataArray):
        da = obj
    else:
        da = obj["tlsc"]

    da = da.astype("float32")
    mean_da = da.mean("t", skipna=True).compute()
    
    # Convert to a plain NumPy float array (no objects), and clean NaNs/Infs
    mean_np = np.asarray(mean_da.values, dtype=np.float32)
    np.nan_to_num(mean_np, copy=False)  # replace NaN/Inf with 0

    # Robust display range
    lo, hi = np.percentile(mean_np, [1, 99])

    plt.figure(figsize=(7, 6))
    plt.imshow(mean_np, cmap="gray", origin="lower", vmin=lo, vmax=hi)
    plt.title("tlsc – mean over time")
    plt.colorbar(label="mean intensity")
    plt.axis("off")
    plt.show()

    return mean_np

def preprocessing1(ds, var="tlsc"):
    # 1. Removing what is seen as a white loop on the image
    da = ds[var].astype("float32")

    #with ProgressBar():
    #struct = da.median("t", skipna = True).compute()   # (y,x) NumPy
    #arr = struct.values
    p_img   = da.quantile(0.999, dim="t", skipna=True).compute()
    arr = p_img.values
    
    # threshold the top 0.5% brightest pixels
    thr = np.percentile(arr, 99.0)
    artifact_mask = arr > thr

    # grow the mask a bit so borders are excluded
    artifact_mask = binary_dilation(artifact_mask, iterations=5)

    # apply mask to the whole stack (those pixels become NaN)
    mask_da = xr.DataArray(artifact_mask, dims=p_img.dims)

    da_masked = da.where(~mask_da)

    plt.figure(figsize=(6,5))
    plt.imshow(artifact_mask, cmap="gray", origin="lower")
    plt.title("Artifact mask")
    plt.axis("off")
    plt.show()
    
    return da_masked

def preprocessing2(ds, var="tlsc"):
    # 2. Normalizing each frame by its mean intensity
    print("Preprocessing 2: Normalizing each frame by its mean intensity")
    da = ds[var].astype("float32")
    thr = 0.15
    da_clip = da.where(da <= thr, thr)

    da_min = float(da_clip.min().compute())
    da_max = float(da_clip.max().compute())

    # Normalize to [0, 1]
    da_norm = (da_clip - da_min) / (da_max - da_min)
    
    return da_norm

if __name__ == "__main__":
    #ds, tlsc, data, T, vmin, vmax = openDataSet(filename)
    #plotSlider(ds, tlsc, data, T, vmin, vmax)
    #mean_image = plotMeanVersion1(ds, T, data)
    #mean_image2 = plotMeanOleg(ds)
    #da_masked = preprocessing1(ds, var="tlsc")
    #da_masked = preprocessing2(ds_single, var="tlsc")
    #mean_image3 = plotMeanVersion2(da_masked, T, data)

    ds_single = openAndShowOneFrame(filename)
    ds_norm = normalizeSingleFrame(ds_single)
    img_bilat, img_nlm, img_tv, img_bspline, img_fft = smoothSF(ds_norm)
    vessels, mask = enhanceVessels(img_tv)
    mask_clean = morphologicalOps(mask)
#    ds_pre = preprocessSingleFrame(ds_single)
    