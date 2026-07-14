# using env_mia environment
import __main__
import matplotlib
from matplotlib.colors import BoundaryNorm, ListedColormap
import matplotlib.pyplot as plt
import tkinter as tk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.widgets import Slider, RectangleSelector, Button
from matplotlib.patches import Rectangle
#matplotlib.use("TkAgg")   # use Tk backend to avoid Qt error
import xarray as xr
import numpy as np
from scipy.ndimage import binary_dilation, spline_filter, label
from skimage.restoration import denoise_bilateral, denoise_nl_means, estimate_sigma
from skimage.filters import sato, frangi, meijering, threshold_otsu
from skimage.restoration import denoise_tv_chambolle
from skimage.morphology import remove_small_objects, remove_small_holes, binary_erosion, binary_dilation


# --- Path to your file ---
path = 'D:/APM_Project/'
#filename = path + '20241011b_control_f_vehicle_adult.nc' 
#filename = path + 'timeAveragedtLSC/20241011b_control_f_vehicle_adult.nc'
filename = path + '20241011b_control_f_vehicle_adult_smallDataset_tyx.nc'

def openAndShowOneFrame(filename):
    
    ds = xr.open_dataset(filename, decode_timedelta=True)
    # Average over all 1000 frames, show average frame:
    mean = ds['tlsc'].mean('t').values.astype(np.float64)
    ds['tlsc'].mean('t').plot.imshow() #  we see darker regions, representing surface vessels, and other details
    
    return ds  

def preprocessSingleFrame(ds):
    da = ds["tlsc"].astype("float32")
    
    # --- Handle time dimension ---
    if "t" in da.dims:
        print("Averaging over time dimension...")
        da = da.mean("t", skipna=True).compute()

    # --- Clip and normalize ---
    thr = 0.15  # threshold to clip static tissue
    da_clipped = da.where(da <= thr, thr)
    da_norm = (da_clipped - da_clipped.min()) / (da_clipped.max() - da_clipped.min())

    # --- Plot normalized image ---
    plt.figure(figsize=(7, 6))
    plt.imshow(da_norm, cmap="gray", origin="lower", vmin=0, vmax=1)
    plt.title("TLSC mean image - normalized")

    # --- Compute and print statistics ---
    vals = da.values.flatten()
    print(f"Mean: {vals.mean():.4f}")
    print(f"Median: {np.median(vals):.4f}")
    print(f"Std dev: {vals.std():.4f}")
    print(f"Min: {vals.min():.4f} | Max: {vals.max():.4f}")

    # --- Categorize into intensity zones ---
    bins = [0.09, 0.13, 0.14, 0.20, 0.28]
    labels = ["Loop (fast flow)", "Smaller vessels", "Static tissue", "Big static"]
    zones = np.digitize(da.values, bins, right=True)

    cmap = ListedColormap(["#2b83ba", "#abdda4", "#ffffbf", "#fdae61"])
    norm = BoundaryNorm(bins, cmap.N, clip=True)

    # --- Plot original image ---
    plt.figure()
    im = plt.imshow(da, cmap="plasma", origin="lower")
    plt.colorbar(im, label="tlsc_tmean")
    plt.title("Original TLSC image")

    # --- Plot categorized zones ---
    plt.figure()
    im2 = plt.imshow(zones, cmap=cmap, origin="lower")
    cbar = plt.colorbar(im2, ticks=np.arange(1, len(labels)+1))
    cbar.ax.set_yticklabels(labels)
    plt.title("TLSC categories (flow zones)")
    plt.tight_layout()
    plt.show()

    return da_norm
def normalizeSingleFrame(ds):
    """
    Normalize the TLSC image (or mean frame if 3D dataset) between 0 and 1.
    """

    da = ds['tlsc'].astype("float32")

    # --- if dataset has time dimension, take mean over time ---
    if 't' in da.dims:
        print("Averaging over time dimension")
        img = da.mean('t', skipna=True).compute()
    else:
        img = da

    # --- convert to numpy array ---
    img = img.values

    # Pixel width info (optional)
    px_um = float(ds.attrs.get("pixel_width_um", 1.0))
    print(f"Loaded image shape: {img.shape}, pixel width = {px_um:.2f} µm")

    # --- Normalize using robust percentile range (1–99%) ---
    lo, hi = np.nanpercentile(img, [1, 99])
    imgc = np.clip(img, lo, hi)
    imgn = (imgc - lo) / (hi - lo + 1e-8)

    # --- Visualization ---
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))

    im0 = ax[0].imshow(img, cmap="plasma", origin="lower")
    ax[0].set_title("Original TLSC image")
    fig.colorbar(im0, ax=ax[0], label="tlsc_tmean")

    im1 = ax[1].imshow(imgn, cmap="plasma", origin="lower")
    ax[1].set_title("Normalized (0–1)")
    fig.colorbar(im1, ax=ax[1], label="Normalized intensity")

    plt.tight_layout()
    plt.show()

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


    #fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    #im0 = ax[0].imshow(imgn, cmap="plasma", origin="lower"); ax[0].set_title("Original normalized")
    #im1 = ax[1].imshow(img_bilat, cmap="plasma", origin="lower"); ax[1].set_title("Bilateral filter")
    #im2 = ax[2].imshow(img_nlm, cmap="plasma", origin="lower"); ax[2].set_title("Non-local means")
    #for i, im in enumerate([im0, im1, im2]):
    #    fig.colorbar(im, ax=ax[i], fraction=0.046, pad=0.04)
    #plt.tight_layout()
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

    im0 = ax[0].imshow(imgn, cmap="plasma", origin="lower", vmin=vmin, vmax=vmax)
    ax[0].set_title("Original normalized")
    im1 = ax[1].imshow(img_tv, cmap="plasma", origin="lower", vmin=vmin, vmax=vmax)
    ax[1].set_title("TV-Chambolle")
    im2 = ax[2].imshow(img_bspline, cmap="plasma", origin="lower", vmin=vmin, vmax=vmax)
    ax[2].set_title("B-spline smoothing")
    im3 = ax[3].imshow(img_fft, cmap="plasma", origin="lower", vmin=vmin, vmax=vmax)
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
    plt.imshow(vesselness, cmap='magma', origin='lower'); 
    plt.title('Vesselness map'); 
    plt.show()

    # Simple thresholding to create a binary mask
#    t = threshold_otsu(vesselness)
#    mask = vesselness >= t  
    t = np.percentile(vesselness, 92) 
    mask = vesselness >= t

    # Visualize mask - overlay on original image
    fig, ax = plt.subplots(1, 3, figsize=(18, 6))
    ax[0].imshow(img_tv, cmap='plasma', origin='lower')
    ax[0].set_title('Smoothed image (TV-Chambolle)')
    ax[1].imshow(mask, cmap='grey', origin='lower')
    ax[1].set_title('mask of enhanced vessels')
    ax[2].imshow(img_tv, cmap='plasma', origin='lower')
    ax[2].imshow(mask, cmap='grey', alpha=0.4, origin='lower')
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
    ax[0].imshow(mask, cmap='gray', origin='lower')
    ax[0].set_title("Before cleaning")
    ax[1].imshow(mask_clean, cmap='gray', origin='lower')
    ax[1].set_title("After removing small objects")
    plt.show()

    fig, ax = plt.subplots(1, 3, figsize=(18, 6))
    ax[0].imshow(img_tv, cmap='plasma', origin='lower')
    ax[0].set_title('Smoothed image (TV-Chambolle)')
    ax[1].imshow(mask_clean, cmap='gray', origin='lower')
    ax[1].set_title('mask of enhanced vessels')
    ax[2].imshow(img_tv, cmap='plasma', origin='lower')
    ax[2].imshow(mask_clean, cmap='grey', alpha=0.4, origin='lower')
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

def selectROI_image(image):
    """
    Let the user select an ROI interactively on the enhanced image.
    
    Parameters
    ----------
    image : np.ndarray
        2D enhanced image (e.g., TV-Chambolle smoothed).

    Returns
    -------
    roi_coords : dict
        Selected ROI coordinates in image array indices:
        keys: 'x1', 'x2', 'y1', 'y2'
    """
    roi_coords = {}

    fig, ax = plt.subplots(figsize=(6,6))
    plt.subplots_adjust(bottom=0.2)
    ax.imshow(image, cmap='gray')
    ax.set_title("Select ROI (drag mouse) and press OK")

    # Rectangle selector callback
    def onselect(eclick, erelease):
        x1, y1 = int(eclick.xdata), int(eclick.ydata)
        x2, y2 = int(erelease.xdata), int(erelease.ydata)
        roi_coords['x1'], roi_coords['x2'] = min(x1, x2), max(x1, x2)
        roi_coords['y1'], roi_coords['y2'] = min(y1, y2), max(y1, y2)
        print(f"ROI selected: x=[{roi_coords['x1']}, {roi_coords['x2']}], "
              f"y=[{roi_coords['y1']}, {roi_coords['y2']}]")

    rect_selector = RectangleSelector(
        ax, onselect,
        useblit=True,
        button=[1],          # left mouse button
        minspanx=5,
        minspany=5,
        spancoords='pixels',
        interactive=True
        )

    # OK button to accept ROI
    ax_ok = plt.axes([0.4, 0.05, 0.2, 0.075])
    btn_ok = Button(ax_ok, 'OK', color='lightgray', hovercolor='lightgreen')

    def accept(event):
        if roi_coords:
            plt.close(fig)
        else:
            print("Please select an ROI before pressing OK.")

    btn_ok.on_clicked(accept)
    plt.show(block=True)

    if not roi_coords:
        raise RuntimeError("ROI was not selected. Try again.")

    return roi_coords


def meanROI_over_time(ds, roi_coords):
    """
    Compute mean intensity over time inside the selected ROI.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset containing 'tlsc'.
    roi_coords : dict
        Selected ROI coordinates: keys 'x1','x2','y1','y2'.

    Returns
    -------
    mean_ts : np.ndarray
        1D array of mean intensity over time.
    time_vals : np.ndarray
        Time values corresponding to each frame.
    """
    x1, x2 = roi_coords['x1'], roi_coords['x2']
    y1, y2 = roi_coords['y1'], roi_coords['y2']

    # Slice dataset for ROI
    roi_da = ds['tlsc'].isel(
        x=slice(x1, x2+1),
        y=slice(y1, y2+1)
    )

    # Mean over spatial dimensions
    mean_ts = roi_da.mean(dim=('y','x'), skipna=True).values

    # Time axis
    time_vals = ds['t'].values if 't' in ds.coords else np.arange(mean_ts.shape[0])

    # Plot time series
    plt.figure(figsize=(8,4))
    plt.plot(time_vals, mean_ts, color='royalblue')
    plt.xlabel("Time (s)")
    plt.ylabel("Mean ROI Intensity")
    plt.title(f"Mean tLSC in ROI x[{x1}:{x2}], y[{y1}:{y2}]")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    return mean_ts, time_vals

def timeSeries(ds, roi_coords, var="tlsc"):
    """
    Extract and plot mean tLSC over the selected ROI for each time frame.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset containing 'tlsc'.
    roi_bounds : dict
        ROI bounds with data array indices: x1, x2, y1, y2

    Returns
    -------
    mean_over_time : np.ndarray
        1D array of mean tLSC values over time for the ROI.
    time_vals : np.ndarray
        Time values corresponding to the frames.
    """
    tlsc = ds[var]
    dims = list(tlsc.dims)

    # infer x/y/time dims (common patterns handled)
    if 'x' in dims and 'y' in dims:
        x_dim = 'x'
        y_dim = 'y'
        #time_dim = [d for d in dims if d not in (x_dim, y_dim)][0]
        other_dims = [d for d in dims if d not in (x_dim, y_dim)]
        if not other_dims:
            raise RuntimeError(f"The variable '{var}' has no time dimension.")
        time_dim = other_dims[0]
    else:
        # fallback: assume (time, y, x)
        if len(dims) >= 3:
            time_dim, y_dim, x_dim = dims[0], dims[1], dims[2]
        else:
            raise RuntimeError(f"Unexpected tlsc dims: {dims}")

    # slice using the mapped data indices (isel stop is exclusive -> +1)
    roi_da = tlsc.isel({x_dim: slice(roi_coords['x1'], roi_coords['x2'] + 1),
                        y_dim: slice(roi_coords['y1'], roi_coords['y2'] + 1)})

    # mean over spatial dims => per-frame series
    mean_over_time = roi_da.mean(dim=(y_dim, x_dim)).values

    # time axis if present
    #if time_dim in tlsc.coords:
    #    time_vals = tlsc[time_dim].values
    #else:
     #   time_vals = np.arange(mean_over_time.shape[0])
    time_vals = tlsc[time_dim].values if time_dim in tlsc.coords else np.arange(mean_over_time.shape[0])

    # plot
    plt.figure(figsize=(8,4))
    plt.plot(time_vals, mean_over_time, markersize=3)
    plt.xlabel(time_dim)
    plt.ylabel('Mean tLSC in ROI')
    plt.title(f"Mean tLSC in ROI x[{roi_coords['x1']}:{roi_coords['x2']}] "
              f"y[{roi_coords['y1']}:{roi_coords['y2']}]")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    return mean_over_time, time_vals
'''
def selectROI_withTk(image):
    matplotlib.use("TkAgg")
    roi = selectROI_image(image)
    # switch back to inline
    matplotlib.use("module://ipykernel.pylab.backend_inline")
    return roi
'''

def selectSingleVessel(mask_clean, img_tv=None):
    """
    Select a single vessel from a binary mask by clicking on it.
    
    Parameters
    ----------
    mask : 2D np.array (bool or 0/1)
        Binary mask of vessels (white = vessels)

    Returns
    -------
    selected_vessel : 2D bool np.array
        Mask of the selected vessel
    """
    #matplotlib.use("TkAgg")  # switch to Tk for interactive click

    labeled_mask, num_features = label(mask_clean)  # label connected components
    print(f"Found {num_features} vessels")
    
    selected_vessel = np.zeros_like(mask_clean, dtype=bool)
    
    root = tk.Tk()
    root.title("Select a vessel")

    fig, ax = plt.subplots()
    canvas = FigureCanvasTkAgg(fig, master=root)
    canvas.get_tk_widget().pack(fill="both", expand=True)
    im_display = ax.imshow(mask_clean, cmap='gray', origin='lower')
    #ax.set_title("Click on a vessel to select it")
    confirmed = [False]
    
    def onclick(event):
        if event.xdata is None or event.ydata is None:
            return
        x, y = int(event.xdata), int(event.ydata)
        label_id = labeled_mask[y, x]
        if label_id == 0:
            print("Clicked background. Click on a vessel.")
            return
        selected_vessel[:,:] = labeled_mask == label_id
        im_display.set_data(selected_vessel)
        im_display.set_cmap('grey')
        fig.canvas.draw()
#        nonlocal selected_vessel
        print(f"Vessel {label_id} selected, presso OK to confirm.")
    fig.canvas.mpl_connect('button_press_event', onclick)
    
    def on_ok():
        confirmed[0] = True
        root.destroy()
    
    btn = tk.Button(root, text="OK", command=on_ok)
    btn.pack()
    
    root.mainloop()
#    cid = fig.canvas.mpl_connect('button_press_event', onclick)
    
#    ax_ok = plt.axes([0.8, 0.01, 0.1, 0.05])
#    btn = Button(ax_ok, 'OK')
#    btn.on_clicked(on_ok)
    
#    plt.show()
    
    if confirmed[0]:
        # Restore inline backend
        plt.close(fig)
        matplotlib.use("module://ipykernel.pylab.backend_inline")      
        
        if img_tv is not None:
            plt.figure(figsize=(7, 6))
            plt.imshow(img_tv, cmap='plasma', origin='lower')
            plt.imshow(selected_vessel, cmap='gray', alpha=0.5, origin='lower')
            plt.title("Selected Vessel Overlay")
            plt.axis('off')
            plt.show()

    else:
        print("Selection canceled or window closed without pressing OK")
        matplotlib.use("module://ipykernel.pylab.backend_inline")
        return None

    return selected_vessel

def vesselMeanOverTime(ds, selected_vessel, var="tlsc"):
    """
    Compute and plot the mean intensity over time within the selected vessel.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset containing the time series (e.g., variable 'tlsc').
    selected_vessel : 2D bool np.ndarray
        Mask of the selected vessel (True = inside vessel).
    var : str, optional
        Variable name in the dataset (default: 'tlsc').

    Returns
    -------
    mean_over_time : np.ndarray
        Mean intensity values over time inside the selected vessel.
    time_vals : np.ndarray
        Time coordinate values.
    """
    da = ds[var]
    
    # --- Ensure the dataset has a time dimension ---
    time_dim = None
    for dim in da.dims:
        if dim.lower().startswith('t'):
            time_dim = dim
            break
    if time_dim is None:
        raise RuntimeError(f"Variable '{var}' has no time dimension.")
        
     # --- Check spatial dimensions (assume y, x order) ---
    spatial_dims = [d for d in da.dims if d != time_dim]
    if len(spatial_dims) != 2:
        raise RuntimeError(f"Expected 2D spatial dims, got {spatial_dims}")

    y_dim, x_dim = spatial_dims

    # --- Broadcast mask to dataset shape and apply it ---
    mask_da = xr.DataArray(selected_vessel, dims=(y_dim, x_dim))
    masked_da = da.where(mask_da)

    # --- Compute mean over spatial dimensions (only vessel pixels) ---
    mean_over_time = masked_da.mean(dim=(y_dim, x_dim), skipna=True).compute()

    # --- Time values ---
    time_vals = ds[time_dim].values if time_dim in ds.coords else np.arange(mean_over_time.shape[0])

    # --- Plot time series ---
    plt.figure(figsize=(8, 4))
    plt.plot(time_vals, mean_over_time, color='royalblue')
    plt.xlabel("Time (s)")
    plt.ylabel("Mean intensity in selected vessel")
    plt.title("Temporal variation of vessel intensity")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    return mean_over_time.values, time_vals
    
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
    #ds_preproc = preprocessSingleFrame(ds_single)
    img_bilat, img_nlm, img_tv, img_bspline, img_fft = smoothSF(ds_norm)
    vessels, mask = enhanceVessels(img_tv)
    mask_clean = morphologicalOps(mask)
    
    selected_vessel = selectSingleVessel(mask, img_tv)
    mean_vessel_ts, time_vals = vesselMeanOverTime(ds_single, selected_vessel, var="tlsc")
#    ds_pre = preprocessSingleFrame(ds_single)

#    roi_coords = selectROI_image(mask_clean)
#    mean_ts = timeSeries(ds_single, roi_coords, var="tlsc")
    
