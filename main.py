# apm_kidney/main.py
import os
from pathlib import Path
import matplotlib
from matplotlib import pyplot as plt
#matplotlib.use("TkAgg")  # if you need Tk on your machine
from readAndOpenImage import openFile, openFolder
from smoothImage import smoothBSpline, smoothTV, smoothFFT, smoothBilateral
from postProcessing import enhanceVessels, morphologicalOps, choosePercentile, binarize, categorizeVesserls, plot_linear_hist_excl_bg
from normalizeImage import normalizeWithPercentile, normalizeWithThreshold, normAdjustedThr
from plotting import vesselHist, plotResults, linearHistogram
from PIL import Image
import numpy as  np

def run_one(path):
    # 1. Open image
    ds, da, px_um = openFile(path)

    # 2. Cut bckg and artifacts with threshold, then normalize to [0, 1] range
    imgNorm = normalizeWithThreshold(da,  thr = 0.148, plot = False)
    #imgNorm = normAdjustedThr(da, thr = None, p_lo=1, top_frac=0.05, lo=90, hi=95, plot=True)
    
    # 3. Smooth image (TV / B-spline / FFT / Bilateral)
    #img_tv = smoothTV(imgNorm, plot=True)
    img_bspline = smoothBSpline(imgNorm)
    #img_fft = smoothFFT(imgNorm, plot=True)
    #img_bilat = smoothBilateral(imgNorm, plot=True)

    # 4. Normalize with percentiles again after smoothing to get the [0, 1] range, also handle outliers
    imgNormP = normalizeWithPercentile(img_bspline, p_lo=1, p_hi=99, plot=False)

    # plot histograms
    imgNormP = np.clip(imgNormP, a_min = 0, a_max = 0.25)
    imgNormP = (imgNormP - imgNormP.min()) / (imgNormP.max() - imgNormP.min())

    #vesselHist(imgNormP, bins=100, vmax=0.25, title="Vessel intensity histogram (0–0.25)", show_stats=True)
    
    # 5. Enhance vessels
    #Vn, mask = enhanceVessels(imgNormP, plot = True)
    #linearHistogram(imgNormP)

    #plot_linear_hist_excl_bg(imgNormP, bins=100, bg_threshold=0.99, title="Histogram (no background)")
    #masks, labels = categorizeVesserls(imgNormP, plot = True)
    mask = binarize(imgNormP, thr = 0.2, plot = False)


    # 6. Apply morphological operations to clean up the vessel mask
    mask_clean = morphologicalOps(mask, ds["tlsc"].values, px_um = px_um, 
                                  plot = False, min_obj_area_um2=180.0)

    return mask_clean

def runAll(path, cols=4, show=True,
                        cmap_img="gray", overlay_alpha=0.35):
    """
    Runs the run_one method for all files in the folder
    Shows all plots  
    """
    
    # 1) Get file names using existing function
    image_files = openFolder(path, plot=False)   # returns just filenames

    if not image_files:
        print("No .nc files found in:", path)
        return

    originals = []
    masks = []
    titles = []

    # 2) Run per file
    for fname in image_files:
        fullpath = os.path.join(path, fname)
        try:
            _, original, _ = openFile(fullpath) 
            mask = run_one(fullpath)   # your existing function

            originals.append(original)
            masks.append(mask)
            titles.append(fname)

            im = Image.fromarray(mask)
            im.save(f"mask_{fname}.jpeg")
            
        except Exception as e:
            print(f"[WARN] Skipping {fname}: {e}")

    if not originals or not masks:
        print("Nothing to plot.")
        return

    n = len(originals)
    cols = max(1, int(cols))
    rows = (n + cols - 1) // cols

    # -------- Figure 1: Originals --------
    fig1, axes1 = plt.subplots(rows, cols, figsize=(4.2*cols, 4.2*rows), constrained_layout=True)
    axes1 = np.atleast_1d(axes1).ravel()
    for i in range(rows * cols):
        ax = axes1[i]
        if i < n:
            ax.imshow(originals[i], cmap=cmap_img, origin="lower")
            ax.set_title(titles[i], fontsize=9)
        ax.axis("off")
    
    # -------- Figure 2: Masks --------
    fig2, axes2 = plt.subplots(rows, cols, figsize=(4.2*cols, 4.2*rows), constrained_layout=True)
    axes2 = np.atleast_1d(axes2).ravel()
    for i in range(rows * cols):
        ax = axes2[i]
        if i < n:
            ax.imshow(masks[i], cmap="gray", origin="lower")
            ax.set_title(titles[i], fontsize=9)
        ax.axis("off")
    
    # -------- Figure 3: Overlays --------
    fig3, axes3 = plt.subplots(rows, cols, figsize=(4.2*cols, 4.2*rows), constrained_layout=True)
    axes3 = np.atleast_1d(axes3).ravel()
    for i in range(rows * cols):
        ax = axes3[i]
        if i < n:
            ax.imshow(originals[i], cmap=cmap_img, origin="lower")
            # overlay mask in a single color with alpha
            ax.imshow(masks[i].astype(float), cmap="gray", origin="lower", alpha=overlay_alpha)
            ax.set_title(titles[i], fontsize=9)
        ax.axis("off")
    
    if show:
        plt.show()

if __name__ == "__main__":
    # --- Path to your file ---
    path = Path('D:/APM_Project/')
    #filename = path / 'images/fromOleg/20241023b_diabet_f_vehicle_adult.nc' #thr = 0.148
    #filename = path / '20241011b_control_f_vehicle_adult' #thr = 0.143
    filename = path / '20241011b_control_f_vehicle_adult_smallDataset_tyx'
    #filename = path / 'images/fromOleg/20241011b_control_f_vehicle_adult.nc'   #thr = 0.1334
    
    #run_one(str(filename))
    
    # Optionally see all:
    folder = r"D:/APM_Project/APM_KidneyProject-Natalia_new/APM_KidneyProject-Natalia_new"
    runAll(path=folder, cols=4, show=True, 
           cmap_img="gray", overlay_alpha=0.35)